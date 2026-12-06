"""Pair EP GPU-projected Nsight ranges across ranks on the report's clock."""

import argparse
import csv
import json
import re
import sqlite3
import statistics
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


RANGE_NAME = re.compile(r"(?<![\w/])moe_ep/(natural|skew-rank1)/rank([01])/iter(\d+)/(experts|combine)(?![\w/])")
GPU_ACTIVITY_TABLES = ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")


@dataclass(frozen=True)
class Projection:
    gpu_start_ns: float
    gpu_duration_ns: float
    host_start_ns: float


def projection_key(name):
    match = RANGE_NAME.search(name)
    if match is not None:
        routing, rank, iteration, stage = match.groups()
        return routing, int(rank), int(iteration), stage
    return None


def add_projection(ranges, key, projection):
    if key in ranges:
        raise ValueError(f"Duplicate projected range: {key}")
    ranges[key] = projection


def read_projections(path):
    ranges = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = {name.strip().partition(" (")[0].casefold(): name for name in reader.fieldnames or ()}
        required = {"name", "projected start", "projected duration", "orig start"}
        if not required <= columns.keys():
            raise ValueError(f"Missing Nsight report columns: {sorted(required - columns.keys())}")
        for row in reader:
            key = projection_key(row[columns["name"]] or "")
            if key is None:
                continue
            add_projection(ranges, key, Projection(
                float(row[columns["projected start"]]),
                float(row[columns["projected duration"]]),
                float(row[columns["orig start"]]),
            ))
    return ranges


def read_sqlite_projections(path):
    ranges = {}
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        required = {"NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_RUNTIME"}
        missing = required - tables
        if missing:
            raise ValueError(f"Missing Nsight SQLite tables: {sorted(missing)}")
        activity = " UNION ALL ".join(
            f"SELECT start, end, globalPid, correlationId FROM {table}"
            for table in GPU_ACTIVITY_TABLES if table in tables
        )
        if not activity:
            raise ValueError("No CUDA GPU activity tables in the Nsight SQLite export")

        # Include process identity because correlation IDs may repeat across ranks.
        # globalTid and globalPid share the same high bits above the 24-bit TID.
        query = f"""
            WITH gpu AS ({activity}),
            ranges AS (
                SELECT n.rowid AS id, n.start, n.end, n.globalTid,
                       COALESCE(NULLIF(n.text, ''), s.value) AS name
                FROM NVTX_EVENTS AS n
                LEFT JOIN StringIds AS s ON s.id = n.textId
                WHERE n.end IS NOT NULL
            )
            SELECT r.name, r.start, MIN(g.start), MAX(g.end)
            FROM ranges AS r
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS api
                ON api.globalTid = r.globalTid AND api.start >= r.start AND api.start < r.end
            JOIN gpu AS g ON g.correlationId = api.correlationId
                AND (g.globalPid >> 24) = (api.globalTid >> 24)
            WHERE r.name LIKE '%moe_ep/%'
            GROUP BY r.id
        """
        for name, host_start, gpu_start, gpu_end in db.execute(query):
            key = projection_key(name)
            if key is not None:
                add_projection(ranges, key, Projection(gpu_start, gpu_end - gpu_start, host_start))
    return ranges


def summarize(ranges, routing, iterations):
    samples = []
    for iteration in range(1, iterations + 1):
        needed = [(routing, 0, iteration, "combine"), (routing, 1, iteration, "combine"),
                  (routing, 1, iteration, "experts")]
        missing = [key for key in needed if key not in ranges]
        if missing:
            raise ValueError(f"Missing projected ranges: {missing}")
        rank0, rank1, experts1 = (ranges[key] for key in needed)
        samples.append({
            "iteration": iteration,
            "host_combine_marker_rank1_minus_rank0_ms": (rank1.host_start_ns - rank0.host_start_ns) / 1e6,
            "gpu_combine_start_rank1_minus_rank0_ms": (rank1.gpu_start_ns - rank0.gpu_start_ns) / 1e6,
            "gpu_rank1_experts_end_minus_rank0_combine_start_ms": (
                experts1.gpu_start_ns + experts1.gpu_duration_ns - rank0.gpu_start_ns
            ) / 1e6,
            "gpu_combine_projected_rank0_ms": rank0.gpu_duration_ns / 1e6,
            "gpu_combine_projected_rank1_ms": rank1.gpu_duration_ns / 1e6,
        })
    return {
        "routing": routing,
        "iterations": samples,
        "median": {
            field: statistics.median(sample[field] for sample in samples)
            for field in samples[0] if field != "iteration"
        },
        "scope": "GPU projection spans and relative starts; durations can include peer waiting",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projection_csv", type=Path, help="nvtx_gpu_proj_trace CSV exported in nanoseconds")
    parser.add_argument("--sqlite", type=Path, help="read-only Nsight SQLite fallback for incomplete CSV projections")
    parser.add_argument("--routing", choices=("natural", "skew-rank1"), required=True)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("iters must be positive")
    try:
        result = summarize(read_projections(args.projection_csv), args.routing, args.iters)
        result["projection_source"] = "nsys_csv"
    except (OSError, ValueError) as csv_error:
        if args.sqlite is None:
            parser.exit(1, f"Could not summarize the Nsight projection: {csv_error}\n")
        try:
            result = summarize(read_sqlite_projections(args.sqlite), args.routing, args.iters)
        except (OSError, sqlite3.Error, ValueError) as sqlite_error:
            parser.exit(1, f"CSV projection: {csv_error}\nSQLite CUDA correlation: {sqlite_error}\n")
        result["projection_source"] = "nsys_sqlite_cuda_correlation"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
