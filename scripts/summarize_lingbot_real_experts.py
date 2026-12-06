"""Summarize GPU kernels attributed to the experts stage of real Layer 0 replay."""

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median


EXPERT_RANGE = re.compile(r"moe_ep/real/rank([01])/iter([1-9]\d*)/experts")


def read_kernels(db):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    api_tables = [name for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER") if name in tables]
    required = {"NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_KERNEL"}
    if not required <= tables or not api_tables:
        raise ValueError("Expected an Nsight SQLite export with both NVTX ranges and CUDA traces")
    apis = " UNION ALL ".join(f"SELECT start, globalTid, correlationId FROM {name}" for name in api_tables)
    rows = db.execute(f"""
        WITH api AS ({apis}), ranges AS (
            SELECT n.start, n.end, n.globalTid, COALESCE(NULLIF(n.text, ''), s.value) AS name
            FROM NVTX_EVENTS AS n
            LEFT JOIN StringIds AS s ON s.id = n.textId
            WHERE n.end IS NOT NULL
        )
        SELECT DISTINCT r.name, r.start, r.end, k.rowid, k.start, k.end,
                        COALESCE(short.value, demangled.value, '<unknown>')
        FROM ranges AS r
        JOIN api ON api.globalTid = r.globalTid AND api.start >= r.start AND api.start < r.end
        JOIN CUPTI_ACTIVITY_KIND_KERNEL AS k ON k.correlationId = api.correlationId
            AND (k.globalPid >> 24) = (api.globalTid >> 24)
        LEFT JOIN StringIds AS short ON short.id = k.shortName
        LEFT JOIN StringIds AS demangled ON demangled.id = k.demangledName
        WHERE r.name GLOB 'moe_ep/real/rank[01]/iter*/experts'
        ORDER BY r.name, k.start, k.end
    """)
    captures = defaultdict(list)
    for name, cpu_start, cpu_end, _, start, end, kernel in rows:
        match = EXPERT_RANGE.fullmatch(name)
        if match:
            captures[tuple(map(int, match.groups()))].append((start, end, kernel, cpu_end - cpu_start))
    return captures


def summarize(captures, iterations):
    expected = {(rank, iteration) for rank in (0, 1) for iteration in range(1, iterations + 1)}
    if set(captures) != expected:
        raise ValueError(f"Expert ranges with correlated kernels differ from expectation. "
                         f"Missing: {sorted(expected - captures.keys())}. Extra: {sorted(captures.keys() - expected)}")
    report = []
    for rank in (0, 1):
        metrics = defaultdict(list)
        totals = defaultdict(lambda: [0, 0])
        for iteration in range(1, iterations + 1):
            kernels = captures[rank, iteration]
            first_start = last_end = kernels[0][0]
            busy_ns = 0
            for start, end, name, _ in kernels:
                busy_ns += max(0, end - max(start, last_end))
                last_end = max(last_end, end)
                totals[name][0] += 1
                totals[name][1] += end - start
            span_ns = last_end - first_start
            metrics["kernels_per_iter"].append(len(kernels))
            metrics["host_nvtx_span_ms"].append(kernels[0][3] / 1e6)
            metrics["gpu_kernel_span_ms"].append(span_ns / 1e6)
            metrics["gpu_kernel_busy_ms"].append(busy_ns / 1e6)
            metrics["gpu_gap_between_attributed_kernels_ms"].append((span_ns - busy_ns) / 1e6)
        top = sorted(totals, key=lambda name: totals[name][1], reverse=True)[:8]
        report.append({
            "rank": rank,
            "p50": {name: median(samples) for name, samples in metrics.items()},
            "top_kernels": [
                {"name": name, "calls": totals[name][0], "total_kernel_ms": totals[name][1] / 1e6}
                for name in top
            ],
        })
    return {"iterations_per_rank": iterations, "ranks": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, help="Nsight SQLite export of the real Layer 0 replay")
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("iters must be positive")
    try:
        with closing(sqlite3.connect(f"{args.sqlite.resolve().as_uri()}?mode=ro", uri=True)) as db:
            report = summarize(read_kernels(db), args.iters)
    except (ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Could not summarize expert kernels: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
