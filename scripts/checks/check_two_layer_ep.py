"""Compare training through a two-layer residual stack of LingBot MoE sublayers."""

import argparse
import json
import os
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from scripts.checks.check_training_ep import (
    GRADIENT_TOLERANCE,
    OUTPUT_TOLERANCE,
    ROUTER_TOLERANCE,
    Checks,
    check_router_logits,
    gather_rank_records,
)
from scripts.moe.training_checkpoint import load_training_shard, save_training_shard
from scripts.moe.expert_parallel_training import TrainableExpertParallelMoe, parameter_role
from scripts.moe.reference import SparseMoeReference
from scripts.benchmarks.replay_layer import load_inputs


LEARNING_RATE = 0.001


def forward_stack(layers, hidden):
    traces = []
    for depth, layer in enumerate(layers):
        # The capture is already the input of MoE 0. Normalize only between the residual blocks.
        layer_input = F.rms_norm(hidden, (hidden.size(-1),), eps=1e-6) if depth else hidden
        layer_input.retain_grad()
        output, logits = layer(layer_input)
        output.retain_grad()
        traces.append((layer_input, output, logits))
        hidden = hidden + output
    return hidden, traces


@torch.no_grad()
def check_layer(reference, parallel, expected, actual, sizes, rank, step, *, same_input):
    ref_input, ref_output, ref_logits = expected
    ep_input, ep_output, ep_logits = actual
    checks = Checks()
    if any(tensor.grad is None for tensor in (ref_input, ref_output, ep_input, ep_output)):
        checks.failures.append("The stack loss must produce gradients at both sides of each MoE sublayer")
    for kind, got, want, tolerance in (
        ("input", ep_input, ref_input, OUTPUT_TOLERANCE),
        ("output", ep_output, ref_output, OUTPUT_TOLERANCE),
        ("input_grad", ep_input.grad, ref_input.grad, GRADIENT_TOLERANCE),
        ("output_grad", ep_output.grad, ref_output.grad, GRADIENT_TOLERANCE),
    ):
        checks.compare(kind, kind, got, want.split(sizes, dim=1)[rank] if want is not None else None, tolerance)
    # Layer 1 can see small upstream differences even in the first step. In that layer,
    # evaluate the projection on the actual local input and separately compare both routes.
    check_router_logits(checks, ep_logits, ref_logits.split(sizes, dim=0)[rank],
                        ep_input, reference, parallel, step, same_input=same_input)
    _, ref_ids, ref_weights = reference.route(ref_input.flatten(0, 1))
    _, ids, weights = parallel.route(ep_input.flatten(0, 1))
    checks.compare("topk_ids", "topk_ids", ids, ref_ids.split(sizes, dim=0)[rank], {"atol": 0, "rtol": 0})
    checks.compare("topk_weights", "topk_weights", weights, ref_weights.split(sizes, dim=0)[rank], ROUTER_TOLERANCE)

    counts = torch.bincount(ids.flatten(), minlength=parallel.config.num_experts)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    totals = counts.tolist()
    rows = sum(totals[int(expert_id)] for expert_id in parallel.experts)
    gradients = dict(reference.named_parameters())
    for key, parameter in parallel.named_parameters():
        checks.compare(f"{parameter_role(key)}_grad", f"{key}.grad", parameter.grad,
                       gradients[key].grad, GRADIENT_TOLERANCE)
    return checks, rows


def build_parallel(config, bundles, device, expert_compute):
    return nn.ModuleList(TrainableExpertParallelMoe(config, expert_compute=expert_compute)
                         for _ in bundles).to(device)


def check_stack(config, bundles, inputs, sizes, device, steps, expert_compute, provenance, checkpoint_dir=None):
    rank = dist.get_rank()
    reference = nn.ModuleList(SparseMoeReference(config) for _ in bundles).to(device)
    parallel = build_parallel(config, bundles, device, expert_compute)
    for ref_layer, ep_layer, bundle in zip(reference, parallel, bundles, strict=True):
        state = bundle["weights"]
        ref_layer.load_state_dict(state, strict=True)
        ep_layer.load_state_dict({key: state[key] for key in ep_layer.state_dict()}, strict=True)

    momentum = 0.9 if checkpoint_dir is not None else 0.0
    sgd = dict(lr=LEARNING_RATE, momentum=momentum, foreach=False)
    optimizers = [torch.optim.SGD(model.parameters(), **sgd) for model in (reference, parallel)]
    restored = False
    layer_fingerprints = [bundle["layer_weights_sha256"] for bundle in bundles]
    full = inputs.to(device).detach().requires_grad_(True)
    local = full.detach().split(sizes, dim=1)[rank].contiguous().requires_grad_(True)
    target = torch.randn(inputs.shape, generator=torch.Generator().manual_seed(4101)).to(device)
    local_target = target.split(sizes, dim=1)[rank]
    elements = torch.tensor(local_target.numel(), dtype=torch.int64, device=device)
    dist.all_reduce(elements, op=dist.ReduceOp.SUM)
    divisor = max(elements.item(), 1)

    passed = True
    for step in range(1, steps + 1):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        full.grad = local.grad = None

        expected, ref_traces = forward_stack(reference, full)
        actual, ep_traces = forward_stack(parallel, local)
        ref_loss = F.mse_loss(expected, target, reduction="sum") / max(target.numel(), 1)
        ep_loss = F.mse_loss(actual, local_target, reduction="sum") / divisor
        total_loss = ep_loss.detach().clone()
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        ref_loss.backward()
        ep_loss.backward()
        for layer in parallel:
            layer.sum_replicated_gradients()

        stack_checks = Checks()
        stack_checks.compare("output", "stack_output", actual, expected.split(sizes, dim=1)[rank], OUTPUT_TOLERANCE)
        stack_checks.compare("loss", "stack_loss", total_loss, ref_loss, OUTPUT_TOLERANCE)
        layer_checks = [
            check_layer(ref, ep, left, right, sizes, rank, step, same_input=depth == 0)
            for depth, (ref, ep, left, right) in enumerate(zip(reference, parallel, ref_traces, ep_traces, strict=True))
        ]
        for optimizer in optimizers:
            optimizer.step()

        layers = []
        with torch.no_grad():
            for bundle, ref, ep, (checks, rows) in zip(bundles, reference, parallel, layer_checks, strict=True):
                reference_parameters = dict(ref.named_parameters())
                for key, parameter in ep.named_parameters():
                    checks.compare(f"{parameter_role(key)}_after_sgd", key, parameter,
                                   reference_parameters[key], OUTPUT_TOLERANCE)
                layers.append({"layer": bundle["layer"], "expert_rows": rows, "max_abs": checks.max_abs,
                               "failure_count": len(checks.failures), "first_failures": checks.failures[:4]})

        records = gather_rank_records({
            "rank": rank, "layers": layers, "stack_max_abs": stack_checks.max_abs,
            "stack_failure_count": len(stack_checks.failures), "stack_failures": stack_checks.failures,
        }, device)
        step_ok = all(not row["stack_failure_count"] and all(not layer["failure_count"] for layer in row["layers"])
                      for row in records)
        passed &= step_ok
        if rank == 0:
            print(json.dumps({
                "kind": "lingbot_two_layer_training", "status": "PASS" if step_ok else "FAIL", "step": step,
                "architecture": "residual_moe_stack_with_interlayer_rmsnorm", "backend": dist.get_backend(),
                "device": device.type, "dtype": "float32", "tokens_by_rank": sizes, "expert_compute": expert_compute,
                "sgd_learning_rate": LEARNING_RATE, "sgd_momentum": momentum,
                "resumed_from_checkpoint": restored, "reference_loss": ref_loss.item(), "parallel_loss": total_loss.item(),
                "layer_weights_sha256": layer_fingerprints,
                "ranks": records, **provenance,
            }), flush=True)
        if checkpoint_dir is not None and step == 1 and step_ok:
            metadata = {
                "format_version": 1, "step": step, "world_size": dist.get_world_size(), "config": asdict(config),
                "layers": [bundle["layer"] for bundle in bundles], "layer_weights_sha256": layer_fingerprints,
                "expert_compute": expert_compute, "sgd": sgd, "activation_sha256": provenance.get("activation_sha256"),
                "selected_sample": provenance.get("selected_sample"),
            }
            path = save_training_shard(checkpoint_dir, parallel, optimizers[1], metadata)
            new_parallel = build_parallel(config, bundles, device, expert_compute)
            new_optimizer = torch.optim.SGD(new_parallel.parameters(), **sgd)
            load_training_shard(checkpoint_dir, new_parallel, new_optimizer, metadata)
            torch.testing.assert_close(new_parallel.state_dict(), parallel.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(new_optimizer.state_dict(), optimizers[1].state_dict(), atol=0, rtol=0)
            local_buffers = sum("momentum_buffer" in state for state in new_optimizer.state.values())
            buffers = gather_rank_records({"rank": rank, "momentum_buffers": local_buffers}, device)
            if not any(row["momentum_buffers"] for row in buffers):
                raise ValueError("The checkpoint test must exercise nonempty optimizer state")
            parallel, optimizers[1], restored = new_parallel, new_optimizer, True
            if rank == 0:
                print(json.dumps({
                    "kind": "lingbot_ep_checkpoint_roundtrip", "status": "PASS", "step": step,
                    "directory": str(path.parent), "state_equal_after_reload": True, "ranks": buffers,
                }), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, nargs=2, required=True, metavar=("LAYER0", "LAYER1"))
    parser.add_argument("--hidden", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--expert-compute", choices=("segments", "batched"), default="segments")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--checkpoint-dir", type=Path, help="save after step 1 and resume with a fresh EP model")
    args = parser.parse_args()
    if args.steps < 1 or args.sample < 0 or os.environ.get("WORLD_SIZE") != "2":
        parser.error("Use two torchrun ranks, a positive step count, and a nonnegative sample index")
    if args.checkpoint_dir is not None and (args.steps < 2 or args.checkpoint_dir.exists()):
        parser.error("Checkpoint validation needs at least two steps and a new checkpoint directory")
    torch.set_num_threads(1)
    bundles = [torch.load(path, weights_only=True, map_location="cpu") for path in args.bundles]
    if any(not bundle.get("layer_weights_sha256") for bundle in bundles):
        parser.error("Both layer bundles must include their checkpoint weight fingerprints")
    if [bundle["layer"] for bundle in bundles] != [0, 1] or bundles[0]["index_sha256"] != bundles[1]["index_sha256"]:
        parser.error("Expected Layers 0 and 1 exported from the same checkpoint")
    config, inputs, provenance = load_inputs(SimpleNamespace(
        hidden=args.hidden, sample=args.sample, synthetic_smoke=None,
    ), bundles[0])
    if asdict(config) != bundles[1]["config"]:
        parser.error("Layer 1 settings must agree with the captured Layer 0 routing configuration")
    sizes = tuple(piece.size(1) for piece in inputs.tensor_split(2, dim=1))

    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        if not check_stack(config, bundles, inputs, sizes, device, args.steps, args.expert_compute,
                           provenance, args.checkpoint_dir):
            raise SystemExit(1)
        if dist.get_rank() == 0:
            print("PASS two-layer EP training checks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
