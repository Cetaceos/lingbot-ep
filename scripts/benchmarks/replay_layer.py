"""Compare and profile one checkpoint-backed MoE layer on saved real activations."""

import argparse
import hashlib
import json
import os
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist

from scripts.benchmarks.benchmark_synthetic import describe_routes, gather_rank_rows, measure_forward_latency, measure_stages, sync_iteration
from scripts.moe.batched_experts import compute_padded_experts, pack_expert_weights
from scripts.moe.expert_parallel import ExpertParallelMoe
from scripts.moe.reference import MoeConfig, SparseMoeReference


def load_inputs(args, bundle):
    config = dict(bundle["config"])
    if args.synthetic_smoke is not None:
        generator = torch.Generator().manual_seed(2026)
        hidden = torch.randn(1, args.synthetic_smoke, config["hidden_size"], generator=generator)
        return MoeConfig(**config), hidden, {"input_origin": "synthetic_smoke", "capture_input_dtype": None}

    capture = torch.load(args.hidden, weights_only=True, map_location="cpu")
    if capture["origin"] != "official_open_loop":
        raise ValueError("Expected activations captured during the official LingBot open-loop evaluator")
    if (capture["index_sha256"], capture["layer"]) != (bundle["index_sha256"], bundle["layer"]):
        raise ValueError("The hidden states and weights belong to different checkpoint indices or layers")
    weights_digest = capture.get("layer_weights_sha256")
    if weights_digest is not None and weights_digest != bundle.get("layer_weights_sha256"):
        raise ValueError("Layer weight fingerprint disagrees with the activation capture. Export the same layer from the capture's checkpoint.")
    config.update(capture["routing_config"])
    samples = capture["inputs"]
    if not samples or any(s.ndim != 3 or s.size(-1) != config["hidden_size"] for s in samples):
        raise ValueError("Expected nonempty [batch, sequence, hidden] activation captures")
    if args.sample is not None and args.sample >= len(samples):
        raise ValueError(f"--sample is out of range; the capture contains {len(samples)} forwards")
    selected = samples if args.sample is None else [samples[args.sample]]
    hidden = torch.cat([sample.reshape(-1, config["hidden_size"]) for sample in selected]).float().unsqueeze(0)
    infer_ids = capture.get("infer_ids", [])
    if infer_ids and args.sample is not None:
        infer_ids = [infer_ids[args.sample]]
    with args.hidden.open("rb") as stream:
        activation_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return MoeConfig(**config), hidden, {
        "input_origin": capture["origin"], "capture_input_dtype": capture["capture_input_dtype"],
        "activation_sha256": activation_digest,
        "checkpoint_match": "layer_sha256" if weights_digest is not None else "index_and_layer",
        "dataset": capture["dataset"], "robot": capture["robot"], "selected_sample": args.sample,
        "captured_forward_shapes": [list(tensor.shape) for tensor in selected], "infer_ids": infer_ids,
    }


def prepare_batched_experts(model, device):
    """Pack a snapshot of the loaded local weights before timing this inference replay."""
    experts = list(model.experts.values())
    num_experts = len(experts)
    weights = pack_expert_weights(experts)
    local_ids = torch.arange(num_experts, device=device)

    def compute(received, counts, counts_by_source):
        if received.size(0) == 0:
            return received
        capacity = max(sum(counts_by_source[expert_id::num_experts]) for expert_id in range(num_experts))
        return compute_padded_experts(received, counts, local_ids, capacity, weights)

    return compute


@torch.inference_mode()
def replay(args, rank, world, device):
    bundle = torch.load(args.bundle, weights_only=True, map_location="cpu")
    config, inputs, provenance = load_inputs(args, bundle)
    if inputs.size(1) < 1:
        raise ValueError("The selected inputs contain no tokens")
    hidden = inputs.tensor_split(world, dim=1)[rank].contiguous().to(device)
    reference = SparseMoeReference(config).eval()
    reference.load_state_dict(bundle["weights"], strict=True)
    reference.to(device)
    full_input = inputs.to(device) if world == 2 else hidden
    full_output, full_logits = reference(full_input)
    _, full_ids, full_weights = reference.route(full_input.reshape(-1, config.hidden_size))
    expected = full_output.tensor_split(world, dim=1)[rank]
    expected_logits, expected_ids, expected_weights = (
        tensor.tensor_split(world, dim=0)[rank] for tensor in (full_logits, full_ids, full_weights)
    )
    del full_input, full_output, full_logits, full_ids, full_weights
    tokens = hidden.reshape(-1, config.hidden_size)
    if world == 2:
        model = ExpertParallelMoe(config, local_compute="segments").eval()
        model.load_state_dict({key: bundle["weights"][key] for key in model.state_dict()}, strict=True)
        model.to(device)
    else:
        model = reference

    forward = model
    if args.ep_local_compute == "batched":
        forward = partial(model, compute_segments=prepare_batched_experts(model, device))
    output, logits = forward(hidden)
    _, ids, weights = model.route(tokens)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(weights, expected_weights, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(logits, expected_logits, atol=1e-6, rtol=1e-5)
    # Changing GEMM row counts can change FP32 summation order with checkpoint weights.
    output_tolerance = {"atol": 5e-5, "rtol": 1e-4}
    torch.testing.assert_close(output, expected, **output_tolerance)
    eager_error = None
    if args.upstream:
        from scripts.checks.check_reference import check_upstream, load_upstream_eager

        eager_error = check_upstream(
            load_upstream_eager(args.upstream), reference, hidden, output, logits, **output_tolerance,
        )

    local_error = (output - expected).abs().max().item() if output.numel() else 0.0
    rank_stats = gather_rank_rows([hidden.size(1), local_error, eager_error or 0.0], device)
    counts = torch.bincount(ids.flatten(), minlength=config.num_experts)
    per_expert = gather_rank_rows(counts.tolist(), device).sum(dim=0).long().tolist()
    record = {
        "kind": "real_layer_replay", "status": "PASS", "layer": bundle["layer"],
        "checkpoint_index_sha256": bundle["index_sha256"], "weight_source": bundle["source"],
        "layer_weights_sha256": bundle.get("layer_weights_sha256"),
        **provenance, "replay_dtype": "float32",
        "routing_config_source": "captured_layer" if args.hidden else bundle["routing_config_source"],
        "device": device.type, "world_size": world, "tokens_by_rank": rank_stats[:, 0].long().tolist(),
        "reference_total_tokens": inputs.size(1),
        "max_abs_vs_single_by_rank": rank_stats[:, 1].tolist(), "routes_by_expert": per_expert,
        "top_k": config.top_k, "router_activation": config.router_activation,
        "routed_scaling_factor": config.routed_scaling_factor,
        "output_tolerance": output_tolerance,
    }
    if args.upstream:
        record["max_abs_vs_upstream_eager_by_rank"] = rank_stats[:, 2].tolist()
    if world == 2:
        record["ep_local_compute"] = args.ep_local_compute
        record.update(describe_routes(model, hidden, device))
        if args.ep_local_compute == "batched":
            size = model.experts_per_rank
            record["padded_expert_rows_by_rank"] = [
                size * max(per_expert[start:start + size]) for start in range(0, len(per_expert), size)
            ]
    del reference, expected, expected_logits, output, logits, expected_ids, expected_weights, ids, weights

    if args.iters or args.trace_iters:
        for _ in range(args.warmup):
            forward(hidden)
        sync_iteration(device)
    if args.iters:
        torch.cuda.reset_peak_memory_stats(device)
        latency, peak = measure_forward_latency(forward, hidden, args.iters, device)
        peak_rows = gather_rank_rows([peak / 1024**2], device)
        record.update(
            warmup=args.warmup, iterations=args.iters,
            latency_p50_ms=latency.quantile(0.50).item(), latency_p95_ms=latency.quantile(0.95).item(),
            tokens_per_second=1000 * inputs.size(1) / latency.mean().item(),
            peak_allocated_mib_by_rank=peak_rows.flatten().tolist(),
        )
        if world == 2 and args.stage_iters:
            record["stage_cuda_p50_ms_by_rank"] = measure_stages(forward, hidden, args.stage_iters, device)
    if args.trace_iters:
        from scripts.profiling.profile_synthetic import trace_iterations

        trace_iterations(forward, hidden, "real", rank, args.trace_iters, device, torch.cuda.nvtx.range)
        record["nvtx_trace_iterations"] = args.trace_iters
    if rank == 0:
        print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--hidden", type=Path, help="hidden states from scripts.inputs.capture_hidden_states")
    inputs.add_argument("--synthetic-smoke", type=int, metavar="TOKENS", help="test real weights with synthetic inputs")
    parser.add_argument("--sample", type=int, help="replay one captured forward; default pools all captured rows")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--upstream", type=Path, help="trusted official qwen2_action_expert.py for eager parity")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=0)
    parser.add_argument("--stage-iters", type=int, default=10)
    parser.add_argument("--ep-local-compute", choices=("segments", "batched"), default="segments")
    parser.add_argument("--trace-iters", type=int, default=0,
                        help="emit NVTX ranges for separate two-rank forwards after warmup")
    args = parser.parse_args()
    if args.synthetic_smoke is not None and args.synthetic_smoke < 1:
        parser.error("synthetic-smoke token count must be positive")
    if args.sample is not None and (args.sample < 0 or args.hidden is None):
        parser.error("--sample requires captured hidden states and a nonnegative index")
    if args.iters < 0 or args.warmup < 1 or args.stage_iters < 0 or (args.iters and args.device != "cuda"):
        parser.error("Timing requires CUDA; warmup must be positive and iteration counts nonnegative")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 2):
        parser.error("Use either one process or two torchrun ranks")
    if args.ep_local_compute == "batched" and world != 2:
        parser.error("Batched local compute requires two EP ranks")
    if args.trace_iters < 0 or (args.trace_iters and (world != 2 or args.device != "cuda" or args.hidden is None)):
        parser.error("Trace iterations must be nonnegative and require captured inputs and two CUDA ranks when enabled")
    torch.set_num_threads(1)
    if args.device == "cuda":
        if torch.cuda.device_count() < world:
            parser.error("Expected one visible CUDA device per rank")
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
    else:
        device = torch.device("cpu")
    if world == 2:
        if args.device == "cuda":
            dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
        else:
            dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        replay(args, dist.get_rank() if world == 2 else 0, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
