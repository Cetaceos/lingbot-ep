"""Inspect local Level 2 inputs and compare measured single-GPU and EP replays."""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path


INDEX = "model.safetensors.index.json"
CAPTURE_IMPORTS = ("numpy", "yaml", "safetensors", "transformers", "torchvision", "matplotlib", "lerobot", "tqdm")


def inventory(root):
    models = root / "models"
    directories = sorted({file.parent for pattern in (INDEX, "*.safetensors") for file in models.rglob(pattern)})
    checkpoints = []
    for path in directories:
        index = path / INDEX
        shards = sorted(file.name for file in path.glob("*.safetensors") if file.is_file())
        missing = []
        if index.is_file():
            names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            missing = sorted(names - set(shards))
        cli = path.parent.parent.parent / "lingbotvla_cli.yaml"
        checkpoints.append({
            "path": str(path), "shards_present": len(shards), "indexed_shards_missing": missing,
            "cli_yaml_present": cli.is_file(),
        })

    datasets = []
    for info in sorted((root / "datasets").rglob("meta/info.json")):
        metadata = json.loads(info.read_text(encoding="utf-8"))
        dataset = info.parent.parent
        datasets.append({
            "path": str(dataset), "episodes_in_metadata": metadata.get("total_episodes"),
            "has_parquet": next((dataset / "data").rglob("*.parquet"), None) is not None,
            "has_video": next((dataset / "videos").rglob("*.mp4"), None) is not None,
        })

    pairs = []
    for base in (models, root / "results"):
        for hidden in sorted(base.rglob("hidden.pt")):
            weights = hidden.with_name("layer0.pt")
            if hidden.stat().st_size and weights.is_file() and weights.stat().st_size:
                pairs.append({"hidden": str(hidden), "bundle": str(weights)})
    processor = os.environ.get("QWEN3VL_PATH", str(models / "Qwen3-VL-4B-Instruct"))
    return {
        "replay_pair_candidates": pairs,
        "checkpoint_candidates": checkpoints,
        "trajectory_candidates": datasets,
        "official_eval_entry_present": (root / "code/lingbot-vla-v2/scripts/open_loop_eval.py").is_file(),
        "capture_imports_missing": [name for name in CAPTURE_IMPORTS if importlib.util.find_spec(name) is None],
        "processor": processor,
        "processor_local_config_present": (Path(processor) / "config.json").is_file(),
    }


def read_replay(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.lstrip().startswith("{")]
    [result] = [row for row in rows if row.get("kind") == "real_layer_replay"]
    if result["input_origin"] != "official_open_loop" or result["device"] != "cuda" or result["status"] != "PASS":
        raise ValueError(f"Expected a successful CUDA replay of captured LingBot activations in {path}")
    return result


def compare(single, parallel):
    if single["world_size"] != 1 or parallel["world_size"] != 2:
        raise ValueError("Expected a one-GPU record followed by a two-GPU EP record")
    for key in (
        "checkpoint_index_sha256", "layer_weights_sha256", "activation_sha256", "layer", "selected_sample", "replay_dtype",
        "reference_total_tokens", "routes_by_expert", "iterations", "warmup",
    ):
        if single[key] != parallel[key]:
            raise ValueError(f"Replays do not match on {key}")

    matrix = parallel["routes_source_by_destination"]
    total_tokens = single["reference_total_tokens"]
    for row, tokens in zip(matrix, parallel["tokens_by_rank"], strict=True):
        if sum(row) != tokens * parallel["top_k"]:
            raise ValueError("Observed routes disagree with the configured Top-k")
    if sum(parallel["tokens_by_rank"]) != total_tokens or total_tokens != sum(single["tokens_by_rank"]):
        raise ValueError("Replays used different total Token counts")
    expert_loads = [sum(column) for column in zip(*matrix, strict=True)]
    stage_rows = parallel["stage_cuda_p50_ms_by_rank"]
    if len(stage_rows) != 2 or stage_rows[0].keys() != stage_rows[1].keys():
        raise ValueError("Missing or mismatched EP stage timings")
    largest_stage = max(stage_rows[0], key=lambda stage: max(row[stage] for row in stage_rows))
    left, right = single["latency_p50_ms"], parallel["latency_p50_ms"]
    if not all(math.isfinite(value) and value > 0 for value in (left, right)):
        raise ValueError("Expected finite positive latencies")
    return {
        "layer": single["layer"], "tokens": total_tokens, "activation_sha256": single["activation_sha256"],
        "checkpoint_match": single["checkpoint_match"],
        "distinct_inferring_observations": len(set(single["infer_ids"])),
        "single_p50_ms": left, "ep_p50_ms": right, "ep_vs_single_speedup": left / right,
        "ep_vs_single_max_abs": max(parallel["max_abs_vs_single_by_rank"]),
        "expert_routes_by_rank": expert_loads, "max_rank_route_fraction": max(expert_loads) / sum(expert_loads),
        "logical_remote_bytes_dispatch_and_combine": parallel["logical_remote_bytes_dispatch_and_combine"],
        "stage_cuda_p50_ms_by_rank": stage_rows,
        "largest_observed_stage_by_max_rank_p50": largest_stage,
        "timing_scope": "Per-stage CUDA Event medians can include dependencies and peer waiting.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="inspect project inputs without starting CUDA or downloading files")
    check.add_argument("--root", type=Path, default=Path.cwd())
    summary = commands.add_parser("compare", help="verify and summarize a measured CUDA replay pair")
    summary.add_argument("single", type=Path)
    summary.add_argument("ep", type=Path)
    args = parser.parse_args()
    try:
        result = inventory(args.root.resolve()) if args.command == "check" else compare(
            read_replay(args.single), read_replay(args.ep),
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Level 2 {args.command}: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
