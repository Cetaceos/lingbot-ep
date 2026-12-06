"""Compare verified 36-layer NCCL schedules in the order A, B, B, A."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from statistics import median

from scripts.checks.check_native_action_ep import ABBA_ORDER, read_verified_run, verify_profile_pair


def verify_pair(baseline_log, candidate_log):
    baseline, candidate = map(read_verified_run, (baseline_log, candidate_log))
    verify_profile_pair(baseline, candidate)
    if (baseline["backend"] != "nccl" or baseline["world_size"] != 2 or baseline["selected_layers"] != list(range(36))
            or baseline["expert_compute"] != "segments" or not baseline["sync_input_gradients"]):
        raise ValueError("Expected a verified 36-layer, two-rank NCCL run using segments and input gradient sync")


def profile_suite(workspace, logs, steps):
    command = ["bash", str(workspace / "scripts/training/run_native_ep.sh"),
               "--nsys", "--sync-input-gradients", "--profile-from", str(logs["A"]),
               "--profile-abba-from", str(logs["B"])]
    summary = None
    env = dict(os.environ, LINGBOT_EP_PROFILE_STEPS=str(steps * len(ABBA_ORDER)))
    with subprocess.Popen(command, cwd=workspace, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith("Overlap summary: "):
                summary = Path(line.removeprefix("Overlap summary: ").strip())
        if code := process.wait():
            raise subprocess.CalledProcessError(code, command)
    if summary is None:
        raise ValueError("No overlap summary from the capture")
    return summary


def read_trials(path, steps):
    result = json.loads(path.read_text(encoding="utf-8"))
    ranks = sorted(result["ranks"], key=lambda row: row["rank"])
    total_steps = steps * len(ABBA_ORDER)
    if result["kind"] != "lingbot_native_ep_overlap" or result["iterations_per_rank"] != total_steps:
        raise ValueError(f"Unexpected summary or step count in {path}")
    if [row["rank"] for row in ranks] != [0, 1] or any(
        [step["step"] for step in row["steps"]] != list(range(1, total_steps + 1)) for row in ranks
    ):
        raise ValueError(f"Incomplete rank or step data in {path}")
    trials = []
    for index, variant in enumerate(ABBA_ORDER):
        start = index * steps
        samples = [row["steps"][start:start + steps] for row in ranks]
        timings = [max(left["host_step_ms"], right["host_step_ms"])
                   for left, right in zip(*samples, strict=True)]
        trials.append({"variant": variant, "slower_rank_step_ms": timings, "slower_rank_p50_ms": median(timings),
                       "overlap_p50_ms_by_rank": [median(s["overlap_ms"] for s in rows) for rows in samples]})
    return trials


def summarize_trials(trials, steps):
    a_first, b_first, b_second, a_second = trials
    a_p50 = median(a_first["slower_rank_step_ms"] + a_second["slower_rank_step_ms"])
    b_p50 = median(b_first["slower_rank_step_ms"] + b_second["slower_rank_step_ms"])
    return {"kind": "lingbot_native_ep_overlap_ab", "order": list(ABBA_ORDER), "steps_per_trial": steps,
            "pooled_p50_ms": {"A": a_p50, "B": b_p50}, "pooled_b_minus_a_pct": 100 * (b_p50 - a_p50) / a_p50,
            "paired_b_minus_a_p50_ms": [b_first["slower_rank_p50_ms"] - a_first["slower_rank_p50_ms"],
                                       b_second["slower_rank_p50_ms"] - a_second["slower_rank_p50_ms"]],
            "trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_log", type=Path)
    parser.add_argument("candidate_log", type=Path)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    workspace = Path(__file__).resolve().parents[2]
    logs = {"A": args.baseline_log.resolve(), "B": args.candidate_log.resolve()}
    try:
        verify_pair(logs["A"], logs["B"])
        results = workspace / "results"
        results.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="lingbot_native_ep_overlap_ab_", dir=results))
        capture = profile_suite(workspace, logs, args.steps)
        trials = read_trials(capture, args.steps)
        report = json.dumps({**summarize_trials(trials, args.steps), "capture_summary": str(capture)}, indent=2)
        summary = out / "overlap_ab.json"
        summary.write_text(report + "\n", encoding="utf-8")
        print(report)
        print(f"A/B summary: {summary}")
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"A/B did not complete: {exc}\n")


if __name__ == "__main__":
    main()
