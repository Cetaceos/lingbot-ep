"""Measure synthetic FP32 single, replicated, and expert-parallel MoE inference."""

import argparse
import json
import os
from datetime import timedelta
from inspect import signature
from statistics import median
from time import perf_counter_ns

import torch
import torch.distributed as dist

from scripts.moe.reference import MoeConfig, SparseMoeReference


def placement_order(config, placement):
    if placement is None:
        return None
    order = list(range(config.num_experts))
    if placement == "split-hot":
        if (config.num_experts, config.top_k) != (32, 4):
            raise ValueError("split-hot is defined for the 32-expert, Top-4 placement experiment")
        order[14:16], order[30:32] = order[30:32], order[14:16]
    elif placement != "contiguous":
        raise ValueError(f"Unknown placement: {placement}")
    return tuple(order)


def build_model(mode, routing, device, ep_local_compute="scan", placement=None):
    torch.manual_seed(2026)
    config = MoeConfig()
    reference = SparseMoeReference(config)
    if routing == "skew-rank1":
        reference.e_score_correction_bias[-config.top_k:] = 2.0
    if mode == "ep":
        from scripts.moe.expert_parallel import ExpertParallelMoe

        options = {} if ep_local_compute == "scan" else {"local_compute": ep_local_compute}
        if placement is not None:
            options["expert_order"] = placement_order(config, placement)
        model = ExpertParallelMoe(config, **options)
        reference_state = reference.state_dict()
        model.load_state_dict({key: reference_state[key] for key in model.state_dict()})
    else:
        model = reference
    return model.to(device).eval()


def gather_rank_rows(values, device):
    if not dist.is_initialized():
        return torch.tensor(values, dtype=torch.float64).unsqueeze(0)
    local = torch.tensor(values, dtype=torch.float64, device=device)
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)
    return torch.stack(gathered).cpu()


def sync_iteration(device):
    if dist.is_initialized():
        dist.barrier(device_ids=[device.index])
    torch.cuda.synchronize(device)


def measure_forward_latency(model, hidden, iterations, device):
    # Align ranks outside the timer and wait for GPU completion inside it.
    local_ms = []
    for _ in range(iterations):
        sync_iteration(device)
        start = perf_counter_ns()
        model(hidden)
        torch.cuda.synchronize(device)
        local_ms.append((perf_counter_ns() - start) / 1e6)
    peak_bytes = torch.cuda.max_memory_allocated(device)
    return gather_rank_rows(local_ms, device).amax(dim=0), peak_bytes


def measure_stages(model, hidden, iterations, device):
    from scripts.moe.expert_parallel import EP_STAGE_MARKS

    events = {name: torch.cuda.Event(enable_timing=True) for name in EP_STAGE_MARKS}
    samples = {name: [] for name in EP_STAGE_MARKS[:-1]}

    def mark(name):
        events[name].record()

    sync_iteration(device)
    model(hidden, mark_stage=mark)  # Initialize lazy CUDA events before collecting samples.
    torch.cuda.synchronize(device)
    for _ in range(iterations):
        sync_iteration(device)
        model(hidden, mark_stage=mark)
        events["end"].synchronize()
        for start, end in zip(EP_STAGE_MARKS, EP_STAGE_MARKS[1:]):
            samples[start].append(events[start].elapsed_time(events[end]))

    stage_names = list(samples)
    rank_medians = gather_rank_rows([median(samples[name]) for name in stage_names], device)
    return [dict(zip(stage_names, values)) for values in rank_medians.tolist()]


def describe_routes(model, hidden, device):
    _, expert_ids, _ = model.route(hidden.flatten(0, 1))
    slots = model.dispatch_expert_ids(expert_ids.flatten())
    by_expert = torch.bincount(slots, minlength=model.config.num_experts)
    local_by_destination = by_expert.reshape(model.world_size, model.experts_per_rank).sum(dim=1)
    routes = gather_rank_rows(local_by_destination.tolist(), device).long()
    remote_routes = int((routes.sum() - routes.trace()).item())
    return {
        "routes_source_by_destination": routes.tolist(),
        "logical_remote_bytes_dispatch_and_combine": 2 * remote_routes * hidden.size(-1) * hidden.element_size(),
    }


@torch.inference_mode()
def benchmark(args, rank, world_size, device):
    model = build_model(args.mode, args.routing, device, args.ep_local_compute, args.placement)
    if rank == 0:
        print(json.dumps({
            "kind": "metadata", "mode": args.mode, "routing": args.routing, "dtype": "float32",
            "torch": torch.__version__, "cuda_build": torch.version.cuda, "world_size": world_size,
            "gpu": torch.cuda.get_device_name(device), "seed": 2026,
            "hidden_size": model.config.hidden_size, "experts": model.config.num_experts,
            "top_k": model.config.top_k, "warmup": args.warmup, "iters": args.iters,
            "stage_iters": args.stage_iters if args.mode == "ep" else 0,
            "ep_local_compute": args.ep_local_compute if args.mode == "ep" else None,
            "placement": args.placement,
        }), flush=True)

    for total_tokens in args.tokens:
        generator = torch.Generator().manual_seed(2026)
        inputs = torch.randn(1, total_tokens, model.config.hidden_size, generator=generator)
        hidden = inputs.tensor_split(world_size, dim=1)[rank].contiguous().to(device)
        for _ in range(args.warmup):
            model(hidden)
        sync_iteration(device)
        torch.cuda.reset_peak_memory_stats(device)

        critical_ms, peak_bytes = measure_forward_latency(model, hidden, args.iters, device)
        rank_usage = gather_rank_rows([hidden.size(1), peak_bytes], device)
        record = {
            "kind": "measurement", "mode": args.mode, "routing": args.routing, "total_tokens": total_tokens,
            "tokens_by_rank": rank_usage[:, 0].long().tolist(),
            "latency_p50_ms": critical_ms.quantile(0.50).item(),
            "latency_p95_ms": critical_ms.quantile(0.95).item(),
            "tokens_per_second": 1000 * total_tokens / critical_ms.mean().item(),
            "peak_allocated_mib_by_rank": (rank_usage[:, 1] / (1024 ** 2)).tolist(),
        }
        if args.mode == "ep":
            record["ep_local_compute"] = args.ep_local_compute
            routing_stats = describe_routes(model, hidden, device)
            if args.placement is not None:
                record["placement"] = args.placement
                per_rank = record["tokens_by_rank"]
                splits = [0, 4] if args.placement == "contiguous" else [2, 2]
                expected_routes = [[count * split for split in splits] for count in per_rank]
                if routing_stats["routes_source_by_destination"] != expected_routes:
                    raise RuntimeError(f"Placement experiment did not reproduce intended routes: {routing_stats}")
            record.update(routing_stats)
            if args.stage_iters:
                record["stage_cuda_p50_ms_by_rank"] = measure_stages(model, hidden, args.stage_iters, device)
        if rank == 0:
            print(json.dumps(record), flush=True)
        del hidden


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("single", "replica", "ep"))
    parser.add_argument("--routing", choices=("natural", "skew-rank1"), default="natural")
    parser.add_argument("--ep-local-compute", choices=("scan", "segments"), default="scan")
    parser.add_argument("--placement", choices=("contiguous", "split-hot"))
    parser.add_argument("--tokens", type=int, nargs="+", default=[8, 32, 128, 512, 2048])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--stage-iters", type=int, default=10)
    args = parser.parse_args()
    if min(args.tokens) < 1 or min(args.warmup, args.iters) < 1 or args.stage_iters < 0:
        parser.error("tokens, warmup, and iters must be positive; stage-iters can be zero")
    if args.mode != "ep" and args.ep_local_compute != "scan":
        parser.error("--ep-local-compute segments requires --mode ep")
    if args.placement and (args.mode != "ep" or args.routing != "skew-rank1"):
        parser.error("--placement requires --mode ep --routing skew-rank1")
    if args.mode == "ep" and (args.stage_iters or args.ep_local_compute == "segments" or args.placement):
        from scripts.moe import expert_parallel

        if args.stage_iters and not hasattr(expert_parallel, "EP_STAGE_MARKS"):
            parser.error(
                "EP stage timing requires the updated scripts/moe/expert_parallel.py. "
                "Sync both benchmark scripts or use --stage-iters 0 for end-to-end timing."
            )
        if args.ep_local_compute == "segments" and "local_compute" not in signature(
            expert_parallel.ExpertParallelMoe
        ).parameters:
            parser.error("EP segments requires the updated scripts/moe/expert_parallel.py. Sync the A/B scripts together.")
        if args.placement and "expert_order" not in signature(expert_parallel.ExpertParallelMoe).parameters:
            parser.error("--placement requires the updated scripts/moe/expert_parallel.py")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    expected_size = 1 if args.mode == "single" else 2
    if world_size != expected_size:
        parser.error(f"{args.mode} mode requires {expected_size} processes")
    if torch.cuda.device_count() < world_size or (world_size > 1 and not dist.is_nccl_available()):
        parser.error("This benchmark requires a visible CUDA device per rank and NCCL for two ranks")

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if world_size > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
    try:
        benchmark(args, dist.get_rank() if world_size > 1 else 0, world_size, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
