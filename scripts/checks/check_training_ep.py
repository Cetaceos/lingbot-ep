"""Check FP32 EP training steps against a single-device MoE reference."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn import functional as F

from scripts.moe.expert_parallel_training import TrainableExpertParallelMoe, parameter_role
from scripts.moe.reference import MoeConfig, SparseMoeReference
from scripts.benchmarks.replay_layer import load_inputs


LEARNING_RATE = 0.01
OUTPUT_TOLERANCE = {"atol": 5e-5, "rtol": 1e-4}
ROUTER_TOLERANCE = {"atol": 1e-6, "rtol": 1e-5}
GRADIENT_TOLERANCE = {"atol": 5e-6, "rtol": 2e-4}


class Checks:
    def __init__(self):
        self.max_abs = {}
        self.failures = []

    def observe(self, category, actual, expected):
        maximum = self.max_abs.setdefault(category, 0.0)
        if actual is not None and expected is not None and actual.numel():
            difference = (actual.detach() - expected.detach()).abs().max().item()
            self.max_abs[category] = max(maximum, difference)

    def compare(self, category, name, actual, expected, tolerance):
        if (actual is None) != (expected is None):
            self.failures.append(f"{name}: unexpected missing or materialized gradient")
        self.observe(category, actual, expected)
        if actual is None or expected is None:
            return
        try:
            torch.testing.assert_close(actual, expected, **tolerance)
        except AssertionError as error:
            self.failures.append(f"{name}: {' '.join(str(error).split())}")


def gather_rank_records(record, device):
    # Use tensor collectives so diagnostic reporting works in the minimal EP environment.
    payload = json.dumps(record).encode("utf-8")
    size = torch.tensor([len(payload)], dtype=torch.int64, device=device)
    sizes = [torch.empty_like(size) for _ in range(dist.get_world_size())]
    dist.all_gather(sizes, size)
    lengths = [entry.item() for entry in sizes]

    message = torch.zeros(max(lengths), dtype=torch.uint8, device=device)
    message[:len(payload)] = torch.tensor(list(payload), dtype=torch.uint8, device=device)
    messages = [torch.empty_like(message) for _ in sizes]
    dist.all_gather(messages, message)
    return [json.loads(bytes(entry[:length].tolist())) for entry, length in zip(messages, lengths, strict=True)]


def check_router_logits(checks, logits, expected, local, reference, parallel, step, *, same_input=True):
    if step == 1 and same_input:
        checks.compare("router_logits", "router_logits", logits, expected, ROUTER_TOLERANCE)
        return
    # Report the raw trajectory difference; verify the projection on the actual local
    # input with the current EP weights when parameters or upstream activations differ.
    checks.observe("router_logits", logits, expected)
    checks.observe("router_weight_before_sgd", parallel.gate.weight, reference.gate.weight)
    same_weight_logits = F.linear(local.flatten(0, 1).float(), parallel.gate.weight.float())
    checks.compare("router_logits_same_weight", "router_logits_same_weight", logits, same_weight_logits,
                   ROUTER_TOLERANCE)


def check_step(reference, parallel, optimizers, full, local, target, sizes, expected_load, step):
    rank = dist.get_rank()
    device = full.device
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    full.grad = None
    local.grad = None

    expected, expected_logits = reference(full)
    output, logits = parallel(local)
    count = torch.tensor(output.numel(), dtype=torch.int64, device=device)
    dist.all_reduce(count, op=dist.ReduceOp.SUM)
    expected_loss = F.mse_loss(expected, target, reduction="sum") / max(expected.numel(), 1)
    local_loss = F.mse_loss(output, target.split(sizes, dim=1)[rank], reduction="sum") / max(count.item(), 1)
    global_loss = local_loss.detach().clone()
    dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)

    expected_loss.backward()
    local_loss.backward()
    parallel.sum_replicated_gradients()

    with torch.no_grad():
        checks = Checks()
        checks.compare("output", "output", output, expected.split(sizes, dim=1)[rank], OUTPUT_TOLERANCE)
        checks.compare("loss", "global_loss", global_loss, expected_loss, OUTPUT_TOLERANCE)
        check_router_logits(checks, logits, expected_logits.split(sizes, dim=0)[rank],
                            local, reference, parallel, step)
        _, expected_ids, expected_weights = reference.route(full.flatten(0, 1))
        _, ids, weights = parallel.route(local.flatten(0, 1))
        checks.compare("topk_ids", "topk_ids", ids, expected_ids.split(sizes, dim=0)[rank], {"atol": 0, "rtol": 0})
        checks.compare("topk_weights", "topk_weights", weights, expected_weights.split(sizes, dim=0)[rank],
                       ROUTER_TOLERANCE)
        expected_input_grad = full.grad.split(sizes, dim=1)[rank] if full.grad is not None else None
        checks.compare("input_grad", "input.grad", local.grad, expected_input_grad, GRADIENT_TOLERANCE)

        counts = torch.bincount(ids.flatten(), minlength=parallel.config.num_experts)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        routes_by_expert = counts.tolist()
        local_expert_ids = [int(expert_id) for expert_id in parallel.experts]
        local_expert_rows = sum(routes_by_expert[expert_id] for expert_id in local_expert_ids)
        if expected_load is not None and local_expert_rows != expected_load[rank]:
            checks.failures.append(f"routed expert rows: got {local_expert_rows}, expected {expected_load[rank]}")
        expected_parameters = dict(reference.named_parameters())
        for key, parameter in parallel.named_parameters():
            role = parameter_role(key)
            checks.compare(f"{role}_grad", f"{key}.grad", parameter.grad, expected_parameters[key].grad,
                           GRADIENT_TOLERANCE)

    for optimizer in optimizers:
        optimizer.step()
    with torch.no_grad():
        for key, parameter in parallel.named_parameters():
            role = parameter_role(key)
            checks.compare(f"{role}_after_sgd", key, parameter, expected_parameters[key], OUTPUT_TOLERANCE)

    rank_record = {
        "rank": rank, "local_expert_rows": local_expert_rows, "max_abs": checks.max_abs,
        "unused_local_experts": sum(routes_by_expert[expert_id] == 0 for expert_id in local_expert_ids),
        "failure_count": len(checks.failures), "first_failures": checks.failures[:4],
    }
    records = gather_rank_records(rank_record, device)
    return {
        "status": "PASS" if all(record["failure_count"] == 0 for record in records) else "FAIL",
        "routes_by_expert": routes_by_expert, "reference_loss": expected_loss.item(),
        "parallel_loss": global_loss.item(), "ranks": records,
    }


def check_case(name, config, state, inputs, sizes, device, provenance, *, input_grad=True, expected_load=None,
               expert_compute="segments", steps=1):
    rank = dist.get_rank()
    reference = SparseMoeReference(config).to(device)
    reference.load_state_dict(state, strict=True)
    parallel = TrainableExpertParallelMoe(config, expert_compute=expert_compute).to(device)
    parallel.load_state_dict({key: state[key] for key in parallel.state_dict()}, strict=True)
    optimizers = [torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, foreach=False) for model in (reference, parallel)]

    full = inputs.to(device).detach().requires_grad_(input_grad)
    local = full.detach().split(sizes, dim=1)[rank].contiguous().requires_grad_(input_grad)
    target = torch.randn(inputs.shape, generator=torch.Generator().manual_seed(4101)).to(device)
    passed = True
    for step in range(1, steps + 1):
        result = check_step(reference, parallel, optimizers, full, local, target, sizes, expected_load, step)
        passed &= result["status"] == "PASS"
        if rank == 0:
            print(json.dumps({
                "kind": "lingbot_ep_training_step", "case": name, "step": step, "expert_compute": expert_compute,
                "device": device.type, "backend": dist.get_backend(), "world_size": 2, "dtype": "float32",
                "tokens_by_rank": sizes, "input_grad_checked": input_grad, "sgd_learning_rate": LEARNING_RATE,
                "output_tolerance": OUTPUT_TOLERANCE, "gradient_tolerance": GRADIENT_TOLERANCE,
                "router_tolerance": ROUTER_TOLERANCE,
                **result, **provenance,
            }), flush=True)
    return passed


def check_synthetic_cases(device, expert_compute="segments", steps=1):
    config = MoeConfig(hidden_size=16, num_experts=8, top_k=2, routed_intermediate_size=12,
                       shared_intermediate_size=20, router_activation="softmax", use_shared_expert_gate=True)
    torch.manual_seed(2026)
    state = SparseMoeReference(config).state_dict()
    passed = True
    for name, sizes, hot_rank, input_grad in (
        ("skewed-rank1", (4, 3), 1, True),
        ("empty-source-rank0", (0, 7), 0, True),
        ("frozen-input-empty-source", (0, 7), 0, False),
        ("both-empty", (0, 0), 0, True),
    ):
        tokens = sum(sizes)
        correction_bias = state["e_score_correction_bias"]
        correction_bias.zero_()
        first = hot_rank * config.num_experts // 2
        correction_bias[first:first + config.top_k] = 2
        inputs = torch.randn((1, tokens, config.hidden_size), generator=torch.Generator().manual_seed(2026))
        expected_load = tuple(tokens * config.top_k if rank == hot_rank else 0 for rank in (0, 1))
        passed &= check_case(name, config, state, inputs, sizes, device, {"input_origin": "synthetic"},
                             input_grad=input_grad, expected_load=expected_load,
                             expert_compute=expert_compute, steps=steps)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--hidden", type=Path)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--expert-compute", choices=("segments", "batched"), default="segments")
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    if os.environ.get("WORLD_SIZE") != "2":
        parser.error("Run with two processes via torchrun")
    if not args.synthetic_only and (args.bundle is None or args.hidden is None):
        parser.error("Provide --bundle and --hidden for the real Layer 0 checks")
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        passed = check_synthetic_cases(device, args.expert_compute, args.steps)
        if not args.synthetic_only:
            bundle = torch.load(args.bundle, weights_only=True, map_location="cpu")
            for name, sample in (("real-pooled", None), ("real-sample0", 0)):
                config, inputs, provenance = load_inputs(SimpleNamespace(
                    hidden=args.hidden, sample=sample, synthetic_smoke=None,
                ), bundle)
                sizes = tuple(piece.size(1) for piece in inputs.tensor_split(2, dim=1))
                provenance.update(layer=bundle["layer"], layer_weights_sha256=bundle["layer_weights_sha256"])
                passed &= check_case(name, config, bundle["weights"], inputs, sizes, device, provenance,
                                     expert_compute=args.expert_compute, steps=args.steps)
        if not passed:
            raise SystemExit(1)
        if dist.get_rank() == 0:
            print("PASS all EP training step checks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
