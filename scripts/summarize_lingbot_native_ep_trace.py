"""Measure same-GPU NCCL and other kernel overlap in native EP training steps."""

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median


STEP = re.compile(r"native_ep/rank([01])/step([1-9]\d*)")
NS_PER_MS = 1_000_000


def read_steps(db):
    rows = db.execute("""
        WITH ranges AS (
            SELECT n.start, n.end, n.globalTid, COALESCE(NULLIF(n.text, ''), s.value) AS name
            FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS s ON s.id = n.textId
            WHERE n.end > n.start
        )
        SELECT r.name, r.start, r.end, k.deviceId,
               MAX(k.start, r.start), MIN(k.end, r.end), COALESCE(short.value, demangled.value, '')
        FROM ranges AS r
        JOIN CUPTI_ACTIVITY_KIND_KERNEL AS k
            ON (k.globalPid >> 24) = (r.globalTid >> 24) AND k.start < r.end AND k.end > r.start
        LEFT JOIN StringIds AS short ON short.id = k.shortName
        LEFT JOIN StringIds AS demangled ON demangled.id = k.demangledName
        WHERE r.name GLOB 'native_ep/rank[01]/step*' AND r.name NOT GLOB 'native_ep/rank[01]/step*/*'
        ORDER BY r.name, k.start, k.end
    """)
    steps = defaultdict(list)
    for name, cpu_start, cpu_end, device, start, end, kernel in rows:
        if match := STEP.fullmatch(name):
            steps[tuple(map(int, match.groups()))].append((cpu_start, cpu_end, device, start, end, kernel))
    return steps


def union_duration(intervals):
    total = end = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize(steps, iterations):
    expected = {(rank, step) for rank in (0, 1) for step in range(1, iterations + 1)}
    if steps.keys() != expected:
        raise ValueError(f"Incomplete trace. Missing rank/step pairs: {sorted(expected - steps.keys())}; "
                         f"unexpected pairs: {sorted(steps.keys() - expected)}")
    ranks = []
    for rank in (0, 1):
        samples = []
        nccl_kernels = defaultdict(int)
        rank_devices = set()
        for step in range(1, iterations + 1):
            rows = steps[rank, step]
            ranges = {(begin, end, device) for begin, end, device, *_ in rows}
            if len(ranges) != 1:
                raise ValueError(f"Expected one host range and CUDA device for rank {rank}, step {step}")
            (cpu_start, cpu_end, device), = ranges
            rank_devices.add(device)
            communication, other = [], []
            for _, _, _, start, end, name in rows:
                if "nccl" in name.lower():
                    communication.append((start, end))
                    nccl_kernels[name] += end - start
                else:
                    other.append((start, end))
            if not (communication and other):
                raise ValueError(f"Missing NCCL or other kernels for rank {rank}, step {step}")
            comm_ns = union_duration(communication)
            other_ns = union_duration(other)
            all_ns = union_duration(communication + other)
            overlap_ns = comm_ns + other_ns - all_ns
            samples.append({
                "step": step, "host_step_ms": (cpu_end - cpu_start) / NS_PER_MS,
                "nccl_kernel_active_ms": comm_ns / NS_PER_MS, "other_kernel_active_ms": other_ns / NS_PER_MS,
                "kernel_active_ms": all_ns / NS_PER_MS, "overlap_ms": overlap_ns / NS_PER_MS,
                "nccl_overlap_fraction": overlap_ns / comm_ns,
                "nccl_kernel_calls": len(communication),
            })
        if len(rank_devices) != 1:
            raise ValueError(f"Expected one CUDA device across all steps for rank {rank}")
        ranks.append({"rank": rank, "device_id": next(iter(rank_devices)), "steps": samples,
                      "p50": {key: median(s[key] for s in samples) for key in samples[0] if key != "step"},
                      "nccl_kernel_duration_sum_ms": {name: total / NS_PER_MS for name, total in sorted(
                          nccl_kernels.items(), key=lambda item: -item[1])[:8]}})
    if ranks[0]["device_id"] == ranks[1]["device_id"]:
        raise ValueError("The capture does not show two distinct GPUs")
    return {"kind": "lingbot_native_ep_overlap", "iterations_per_rank": iterations, "ranks": ranks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    try:
        with closing(sqlite3.connect(f"{args.sqlite.resolve().as_uri()}?mode=ro", uri=True)) as db:
            result = summarize(read_steps(db), args.steps)
    except (sqlite3.Error, ValueError) as exc:
        parser.exit(1, f"Could not summarize the Nsight training capture: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
