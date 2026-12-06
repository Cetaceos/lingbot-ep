"""Compare two-rank expert-parallel MoE against the single-device reference."""

import argparse
import os
from dataclasses import replace
from datetime import timedelta

import torch
import torch.distributed as dist

from scripts.benchmarks.benchmark_synthetic import describe_routes, placement_order
from scripts.moe.expert_parallel import ExpertParallelMoe
from scripts.moe.reference import MoeConfig, SparseMoeReference


def check_case(name, config, shapes, preferred_experts, device, local_compute="scan", placement=None):
    rank = dist.get_rank()
    torch.manual_seed(2026)
    reference = SparseMoeReference(config).to(device).eval()
    if preferred_experts is not None:
        reference.e_score_correction_bias[preferred_experts] = 2.0

    order = placement_order(config, placement)
    parallel = ExpertParallelMoe(config, local_compute=local_compute, expert_order=order).to(device).eval()
    reference_state = reference.state_dict()
    parallel.load_state_dict({name: reference_state[name] for name in parallel.state_dict()})
    experts_per_rank = config.num_experts // 2
    logical_order = range(config.num_experts) if order is None else order
    expected_local_ids = logical_order[rank * experts_per_rank:(rank + 1) * experts_per_rank]
    if list(parallel.experts) != [str(expert_id) for expert_id in expected_local_ids]:
        raise AssertionError(f"{name}: incorrect local expert ownership on rank {rank}")

    generator = torch.Generator().manual_seed(2500 + rank)
    hidden = torch.randn(*shapes[rank], config.hidden_size, generator=generator).to(device)
    expected, expected_logits = reference(hidden)
    flat = hidden.reshape(-1, config.hidden_size)
    _, choices, weights = reference.route(flat)
    _, parallel_choices, parallel_weights = parallel.route(flat)
    torch.testing.assert_close(parallel_choices, choices)
    torch.testing.assert_close(parallel_weights, weights)
    sorted_choices = choices.sort(dim=-1).values
    if preferred_experts is None:
        if sorted_choices.unique(dim=0).size(0) < 2:
            raise AssertionError(f"{name}: expected different expert sets across input rows")
    else:
        expected_choices = torch.tensor(preferred_experts, device=device).expand_as(choices)
        torch.testing.assert_close(sorted_choices, expected_choices)

    global_counts = torch.bincount(choices.flatten(), minlength=config.num_experts)
    dist.all_reduce(global_counts)
    rows_per_expert = dict.fromkeys(parallel.experts, 0)

    def record_rows(expert_id):
        def hook(_module, inputs, _output):
            rows_per_expert[expert_id] += inputs[0].size(0)

        return hook

    hooks = [expert.register_forward_hook(record_rows(expert_id)) for expert_id, expert in parallel.experts.items()]
    try:
        with torch.inference_mode():
            actual, actual_logits = parallel(hidden)
    finally:
        for hook in hooks:
            hook.remove()

    torch.testing.assert_close(actual_logits, expected_logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    expected_counts = [global_counts[expert_id].item() for expert_id in expected_local_ids]
    if list(rows_per_expert.values()) != expected_counts:
        raise AssertionError(f"{name}: rank {rank} expert loads {rows_per_expert}, expected {expected_counts}")

    max_error = (actual - expected).abs().max().item() if actual.numel() else 0.0
    extra = ""
    if placement:
        stats = describe_routes(parallel, hidden, device)
        splits = [[0, 4096], [0, 4096]] if placement == "contiguous" else [[2048, 2048], [2048, 2048]]
        if stats["routes_source_by_destination"] != splits:
            raise AssertionError(f"Unexpected destination counts: {stats}")
        if stats["logical_remote_bytes_dispatch_and_combine"] != 25_165_824:
            raise AssertionError(f"Unexpected logical traffic: {stats}")
        extra = f" placement={placement} remote_bytes=25165824"
    print(
        f"PASS {name} rank={rank} input_tokens={choices.size(0)} "
        f"expert_rows={sum(rows_per_expert.values())} max_abs={max_error:.3e} local_compute={local_compute}{extra}",
        flush=True,
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--ep-local-compute", choices=("scan", "segments", "both"), default="scan")
    parser.add_argument("--placement-ab", action="store_true", help="verify the 2048-token controlled placement pair")
    args = parser.parse_args()
    if os.environ.get("WORLD_SIZE") != "2":
        parser.error("Launch with torchrun --nproc-per-node=2")

    local_rank = int(os.environ["LOCAL_RANK"])
    if args.device == "cuda":
        if not dist.is_nccl_available() or torch.cuda.device_count() < 2:
            parser.error("CUDA validation requires NCCL and two visible GPUs")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    torch.set_num_threads(1)
    dist.init_process_group(backend, timeout=timedelta(seconds=60))
    try:
        if dist.get_rank() == 0:
            print(
                f"torch={torch.__version__} backend={backend} dtype=float32 world_size=2 "
                f"ep_local_compute={args.ep_local_compute}",
                flush=True,
            )
        full = MoeConfig()
        small = replace(full, hidden_size=16, routed_intermediate_size=12, shared_intermediate_size=20)
        gated = replace(small, router_activation="softmax", norm_topk_prob=False, use_shared_expert_gate=True)
        cases = (
            ("32x4-bidirectional", full, ((2, 3), (1, 5)), [0, 1, 16, 17]),
            ("dynamic-routing", small, ((2, 5), (3, 4)), None),
            ("skewed-rank-1", small, ((2, 2), (1, 3)), [16, 17, 18, 19]),
            ("empty-source-rank-0", gated, ((1, 0), (2, 3)), [0, 1, 16, 17]),
            ("both-empty", small, ((1, 0), (0, 2)), [0, 1, 16, 17]),
        )
        modes = ("scan", "segments") if args.ep_local_compute == "both" else (args.ep_local_compute,)
        for local_compute in modes:
            for name, config, shapes, experts in cases:
                check_case(name, config, shapes, experts, device, local_compute)
        if args.placement_ab:
            for placement in ("contiguous", "split-hot"):
                check_case("placement-ab", full, ((1, 1024), (1, 1024)), [28, 29, 30, 31],
                           device, "segments", placement)
        dist.barrier()
        if dist.get_rank() == 0:
            print("All expert-parallel checks passed.", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
