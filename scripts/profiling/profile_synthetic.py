"""Annotate two-GPU EP inference for Nsight Systems or PyTorch Profiler."""

import argparse
import json
import os
from contextlib import ExitStack, nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from scripts.benchmarks.benchmark_synthetic import build_model, describe_routes, gather_rank_rows, sync_iteration


def trace_iterations(model, hidden, routing, rank, iterations, device, annotate):
    for iteration in range(1, iterations + 1):
        sync_iteration(device)
        prefix = f"moe_ep/{routing}/rank{rank}/iter{iteration}"
        with annotate(prefix), ExitStack() as stage:
            def mark(name):
                stage.close()
                if name != "end":
                    stage.enter_context(annotate(f"{prefix}/{name}"))

            model(hidden, mark_stage=mark)
            with annotate(f"{prefix}/drain"):
                torch.cuda.synchronize(device)


@torch.inference_mode()
def capture(args, rank, device):
    model = build_model("ep", args.routing, device, ep_local_compute="segments")
    generator = torch.Generator().manual_seed(2026)
    inputs = torch.randn(1, args.tokens, model.config.hidden_size, generator=generator)
    hidden = inputs.tensor_split(2, dim=1)[rank].contiguous().to(device)
    ranks = gather_rank_rows([os.getpid(), hidden.size(1)], device).long().tolist()
    routes = describe_routes(model, hidden, device)
    if rank == 0:
        print(json.dumps({
            "kind": "profile", "collector": args.collector, "routing": args.routing,
            "ep_local_compute": "segments", "tokens": args.tokens, "seed": 2026,
            "torch": torch.__version__, "cuda_build": torch.version.cuda, "dtype": "float32",
            "warmup": args.warmup, "profile_iterations": args.iters,
            "pids_by_rank": [pid for pid, _ in ranks],
            "tokens_by_rank": [count for _, count in ranks], **routes,
        }), flush=True)

    for _ in range(args.warmup):
        model(hidden)
    sync_iteration(device)

    if args.collector == "torch":
        context = torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
        ])
        annotate = torch.profiler.record_function
    else:
        context = nullcontext()
        annotate = torch.cuda.nvtx.range

    with context as profiler:
        trace_iterations(model, hidden, args.routing, rank, args.iters, device, annotate)

    if profiler is not None:
        profiler.export_chrome_trace(str(args.out_dir / f"{args.routing}_rank{rank}.trace.json"))
    sync_iteration(device)
    if rank == 0:
        print(f"PASS capture routing={args.routing} collector={args.collector} ranks=2", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing", required=True, choices=("natural", "skew-rank1"))
    parser.add_argument("--collector", choices=("nsys", "torch"), default="nsys")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()
    if args.tokens < 2 or min(args.warmup, args.iters) < 1:
        parser.error("tokens must be at least two, and warmup and iters must be positive")
    if os.environ.get("WORLD_SIZE") != "2":
        parser.error("Launch with torchrun --nproc-per-node=2")
    if torch.cuda.device_count() < 2 or not dist.is_nccl_available():
        parser.error("Profiling requires two visible GPUs and NCCL")
    if args.collector == "torch" and torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        parser.error("This PyTorch build does not advertise CUDA profiler activity")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
    try:
        capture(args, dist.get_rank(), device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
