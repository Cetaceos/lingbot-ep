"""Check two-rank MoE training inside the native LingBot action loss."""

import argparse
import faulthandler
import hashlib
import json
import math
import os
import sys
import traceback
from contextlib import ExitStack, nullcontext
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from torch import nn
from torch.nn import functional as F

from scripts.checks.check_native_action_loss import (
    SEED,
    action_loss,
    add_native_batch_args,
    freeze_earlier_moe_calls,
    gradient_report,
    load_native_batch,
    make_reference,
)
from scripts.checks.check_training_ep import Checks, gather_rank_records
from scripts.moe.expert_parallel_training import TrainableExpertParallelMoe, parameter_role


LOSS_TOLERANCE = {"atol": 5e-4, "rtol": 0.02}
GRADIENT_MAX_RTOL = 0.02
GRADIENT_MAX_FLOOR = 1e-5
GRADIENT_L2_RTOL = 0.02
GRADIENT_L2_RMS_FLOOR = 1e-6
PARAMETER_ROUNDING_RTOL = 4 * torch.finfo(torch.float32).eps
LEARNING_RATE = 0.001
ABBA_ORDER = ("A", "B", "B", "A")


def report_phase(message):
    print(f"[rank {dist.get_rank()}] {message}", flush=True)


def restore_token_order(local_rows, sizes, *, differentiable=False):
    pad_rows = max(sizes) - local_rows.size(0)
    padded = F.pad(local_rows, (0, 0, 0, pad_rows)).contiguous()
    if differentiable:
        gathered = all_gather(padded)
    else:
        gathered = [torch.empty_like(padded) for _ in sizes]
        dist.all_gather(gathered, padded)
    return torch.cat([tensor[:size] for tensor, size in zip(gathered, sizes, strict=True)], dim=0)


class OrderedActionMoeShard(TrainableExpertParallelMoe):
    def _sum_routed_rows(self, tokens, contributions, packed_rows, packed_routes):
        per_route = torch.empty_like(contributions).index_copy(0, packed_routes, contributions)
        return per_route.reshape(tokens.size(0), self.config.top_k, tokens.size(-1)).sum(dim=1)


def aligned_reference(block, tokens, sizes):
    parts = tokens.split(sizes, dim=0)
    routes = [block.route(part) for part in parts]
    logits, chosen, weights = (torch.cat(group, dim=0) for group in zip(*routes, strict=True))
    top_k = block.config.top_k
    expert_ids = chosen.flatten()
    per_route = tokens.new_empty((expert_ids.numel(), tokens.size(-1)))
    flat_weights = weights.flatten()
    for expert_id, expert in enumerate(block.experts):
        rows = torch.where(expert_ids == expert_id)[0]
        if rows.numel() == 0:
            continue
        value = expert(tokens.index_select(0, rows // top_k))
        value = value * flat_weights.index_select(0, rows).unsqueeze(1)
        per_route.index_copy_(0, rows, value)
    # Each rank uses its own token batch shape for shared compute and sums the original Top-k slots.
    per_token = per_route.reshape(tokens.size(0), top_k, tokens.size(-1)).split(sizes, dim=0)
    output = torch.cat([value.sum(dim=1) + block.shared_output(part)
                        for value, part in zip(per_token, parts, strict=True)], dim=0)
    return output, logits


class ActionPolicyMoe(nn.Module):
    """Use FP32 for the selected MoE; return replicated hidden states to the policy."""

    def __init__(self, block, layer, *, expert_parallel=False, sync_input_gradients=False):
        super().__init__()
        self.block = block
        self.layer = layer
        self.expert_parallel = expert_parallel
        self.sync_input_gradients = sync_input_gradients
        self.tokens_by_rank = None
        self.profile_path = None

    def _mark_stage(self, stage):
        report_phase(f"EP layer {self.layer}: {stage}")

    def _sync_input_gradient(self, gradient):
        if self.profile_path is None:
            self._mark_stage("synchronizing replicated input gradients")
            annotation = nullcontext()
        else:
            annotation = torch.cuda.nvtx.range(f"{self.profile_path}/input_gradients")
        with annotation:
            combined = gradient.clone(memory_format=torch.contiguous_format)
            dist.all_reduce(combined, op=dist.ReduceOp.SUM)
            # Output all-gather backward has already summed the replicated loss
            # gradients. Restore the per-replica scale for upstream BF16 branches.
            return combined.div_(dist.get_world_size())

    def _forward_shard(self, local, sizes):
        with ExitStack() as stages:
            def mark(stage):
                if self.profile_path is None:
                    self._mark_stage(stage)
                else:
                    stages.close()
                    if stage not in ("end", "replicated output ready"):
                        stages.enter_context(torch.cuda.nvtx.range(f"{self.profile_path}/{stage}"))

            with torch.autocast(device_type=local.device.type, enabled=False):
                output, logits = self.block(local.unsqueeze(0), mark_stage=mark)
            mark("output all-gather")
            output = restore_token_order(output.squeeze(0), sizes, differentiable=torch.is_grad_enabled())
            mark("router logits all-gather")
            logits = restore_token_order(logits.detach(), sizes)
            mark("replicated output ready")
            return output, logits

    def forward(self, hidden):
        record_activations = self.profile_path is None
        if record_activations:
            self.input_activation = hidden.detach().clone()
        flat = hidden.flatten(0, 1).float()
        if flat.size(0) == 0:
            raise ValueError("The native action batch must contain at least one token")
        world = dist.get_world_size()
        rank = dist.get_rank()
        sizes = [part.size(0) for part in flat.tensor_split(world, dim=0)]
        self.tokens_by_rank = sizes
        if self.expert_parallel:
            if self.sync_input_gradients and flat.requires_grad:
                flat.register_hook(self._sync_input_gradient)
            local = flat.split(sizes, dim=0)[rank]
            output, logits = self._forward_shard(local, sizes)
        else:
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                output, logits = aligned_reference(self.block, flat, sizes)
        if record_activations:
            self.output_fp32 = output.detach()
        output = output.to(hidden.dtype).reshape_as(hidden).clone()
        if record_activations:
            self.output_activation = output.detach().clone()
        return output, logits


def batch_fingerprint(batch):
    digest = hashlib.sha256()
    for key, tensor in sorted(batch.items()):
        cpu = tensor.detach().to("cpu").contiguous()
        digest.update(json.dumps([key, list(cpu.shape), str(cpu.dtype)]).encode())
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def compare_gradients(reference, parallel, checks):
    expected = dict(reference.named_parameters())
    relative_l2 = {}
    gradient_budgets = {}
    for name, parameter in parallel.named_parameters():
        role = parameter_role(name)
        actual, target = parameter.grad, expected[name].grad
        if actual is None or target is None:
            checks.compare(f"{role}_grad", name, actual, target, {"rtol": 0, "atol": 0})
            gradient_budgets[name] = 0.0
            continue
        max_budget = GRADIENT_MAX_RTOL * target.abs().max().item() + GRADIENT_MAX_FLOOR
        gradient_budgets[name] = max_budget
        checks.compare(f"{role}_grad", name, actual, target, {"rtol": 0, "atol": max_budget})
        # BF16 layers around the selected MoEs can round partial gradients differently.
        # Bound the total error as well as individual elements, including near zero.
        error_norm = torch.linalg.vector_norm(actual - target).item()
        target_norm = torch.linalg.vector_norm(target).item()
        floor = GRADIENT_L2_RMS_FLOOR * math.sqrt(target.numel())
        relative_l2[role] = max(relative_l2.get(role, 0.0), error_norm / max(target_norm, floor))
        if error_norm > GRADIENT_L2_RTOL * target_norm + floor:
            checks.failures.append(f"{name}: L2 gradient error {error_norm:.4g}, target norm {target_norm:.4g}")
    return relative_l2, gradient_budgets


def stage_reference_gradient(staged, name, parameter):
    gradient = parameter.grad.detach().cpu()
    if name in staged:
        staged[name].add_(gradient)
    else:
        staged[name] = gradient
    parameter.grad = None


def profile_ep_training(policy, batch, wrappers, device, steps, *, verified_run=None, step_offset=0, start_capture=True):
    rank = dist.get_rank()
    world = dist.get_world_size()
    optimizer = torch.optim.SGD((p for wrapper in wrappers for p in wrapper.parameters()),
                                lr=LEARNING_RATE, foreach=False)
    losses = []

    def training_step(annotate):
        optimizer.zero_grad(set_to_none=True)
        with annotate("forward"):
            loss, _ = action_loss(policy, batch)
        with annotate("backward"):
            (loss / world).backward()
        with annotate("replicated_parameter_gradients"):
            for wrapper in wrappers:
                wrapper.block.sum_replicated_gradients()
        with annotate("sgd"):
            optimizer.step()
        return loss.detach()

    if verified_run is not None:
        report_phase("Warming up with one EP training step from checkpoint weights")
        loss = training_step(lambda _: nullcontext()).item()
        observed = gather_rank_records({"rank": rank, "loss": loss}, device)
        expected = {row["rank"]: row["ep_action_loss"] for row in verified_run["ranks"]}
        if any(not math.isclose(row["loss"], expected[row["rank"]], abs_tol=LOSS_TOLERANCE["atol"],
                                rel_tol=LOSS_TOLERANCE["rtol"]) for row in observed):
            raise ValueError("EP warm-up action loss does not match the verified run")
        report_phase(f"EP warm-up action loss: {loss:.8g}")

    torch.cuda.synchronize(device)
    dist.barrier()
    capture = torch.cuda.profiler.profile() if start_capture and rank == 0 else nullcontext()
    with capture:
        dist.barrier()  # Both ranks enter the training ranges after rank 0 starts capture.
        torch.cuda.synchronize(device)
        for step in range(step_offset + 1, step_offset + steps + 1):
            prefix = f"native_ep/rank{rank}/step{step}"
            for wrapper in wrappers:
                wrapper.profile_path = f"{prefix}/layer{wrapper.layer}"
            with torch.cuda.nvtx.range(prefix):
                loss = training_step(lambda phase: torch.cuda.nvtx.range(f"{prefix}/{phase}"))
                torch.cuda.synchronize(device)
            losses.append(loss.item())
        dist.barrier()
        torch.cuda.synchronize(device)
    for wrapper in wrappers:
        wrapper.profile_path = None
    report_phase(f"Captured {steps} EP training steps, action losses {losses}")


def install_ep_shard(layers, index, reference, device, expert_compute, sync_input_gradients, *, overlap_shared_with_counts):
    parallel = OrderedActionMoeShard(reference.config, expert_compute=expert_compute,
                                    overlap_shared_with_counts=overlap_shared_with_counts).to(device)
    state = reference.state_dict()
    parallel.load_state_dict({key: state[key] for key in parallel.state_dict()}, strict=True)
    wrapper = ActionPolicyMoe(parallel, index, expert_parallel=True, sync_input_gradients=sync_input_gradients)
    layers[index].mlp = wrapper
    return wrapper


def read_verified_run(path):
    with path.open(encoding="utf-8-sig") as log:
        result, = (json.loads(line) for line in log if line.startswith('{"kind": "lingbot_native_action_ep"'))
    if result.get("status") != "PASS":
        raise ValueError("The supplied run.log must contain a passing native EP result")
    return result


def verify_profile_pair(baseline, candidate):
    common = ("backend", "world_size", "selected_layers", "batch_sha256", "layer_weights_sha256",
              "expert_compute", "sync_input_gradients", "sgd_learning_rate", "policy_dtype", "selected_moe_dtype")
    mismatches = [key for key in common if baseline[key] != candidate[key]]
    if mismatches:
        raise ValueError(f"Validation runs differ: {', '.join(mismatches)}")
    if baseline.get("overlap_shared_with_counts", False) or not candidate.get("overlap_shared_with_counts", False):
        raise ValueError("Expected synchronous counts in A and shared-expert overlap in B")


def profile_abba(policy, batch, wrappers, initial_shards, device, steps, verified_run, verified_candidate):
    steps_per_trial = steps // len(ABBA_ORDER)
    records = {"A": verified_run, "B": verified_candidate}
    dist.barrier()
    torch.cuda.synchronize(device)
    capture = torch.cuda.profiler.profile() if dist.get_rank() == 0 else nullcontext()
    with capture:
        dist.barrier()
        for trial, variant in enumerate(ABBA_ORDER):
            report_phase(f"A/B trial {trial + 1}/{len(ABBA_ORDER)} ({variant})")
            for wrapper, initial in zip(wrappers, initial_shards, strict=True):
                wrapper.block.zero_grad(set_to_none=True)
                wrapper.block.load_state_dict(initial, strict=True)
                wrapper.block.overlap_shared_with_counts = variant == "B"
            profile_ep_training(policy, batch, wrappers, device, steps_per_trial, verified_run=records[variant],
                                step_offset=trial * steps_per_trial, start_capture=False)


def profile_verified_ep(policy, layers, selected, batch, checkpoint, device, expert_compute, sync_input_gradients,
                        profile_steps, verified_run, *, overlap_shared_with_counts=False, verified_candidate=None):
    expected = {
        "backend": dist.get_backend(), "world_size": dist.get_world_size(), "selected_layers": selected,
        "batch_sha256": batch_fingerprint(batch), "expert_compute": expert_compute,
        "sync_input_gradients": sync_input_gradients, "sgd_learning_rate": LEARNING_RATE,
    }
    mismatches = [key for key, value in expected.items() if verified_run.get(key) != value]
    if verified_run.get("overlap_shared_with_counts", False) != overlap_shared_with_counts:
        mismatches.append("overlap_shared_with_counts")
    if mismatches:
        raise ValueError(f"Profile setting differs from the verified run: {', '.join(mismatches)}")
    wrappers = []
    initial_shards = []
    for index, expected_hash in zip(selected, verified_run["layer_weights_sha256"], strict=True):
        report_phase(f"Verifying checkpoint and loading EP shard for layer {index}")
        reference, fingerprint = make_reference(checkpoint, index, layers[index].mlp, torch.device("cpu"),
                                                compute_dtype=torch.float32)
        if fingerprint != expected_hash:
            raise ValueError(f"Layer {index} checkpoint fingerprint differs from the verified run")
        wrapper = install_ep_shard(layers, index, reference, device, expert_compute, sync_input_gradients,
                                   overlap_shared_with_counts=overlap_shared_with_counts)
        wrappers.append(wrapper)
        if verified_candidate is not None:
            state = reference.state_dict()
            initial_shards.append({key: state[key] for key in wrapper.block.state_dict()})
            del state
        del reference
    report_phase("Verified action batch, checkpoint weights, and EP settings")
    if verified_candidate is None:
        profile_ep_training(policy, batch, wrappers, device, profile_steps, verified_run=verified_run)
    else:
        profile_abba(policy, batch, wrappers, initial_shards, device, profile_steps, verified_run, verified_candidate)


def compare_ep_step(policy, layers, selected, batch, checkpoint, device, expert_compute, *, offload_reference=False,
                    sync_input_gradients=False, overlap_shared_with_counts=False, profile_steps=0):
    rank = dist.get_rank()
    world = dist.get_world_size()
    signature = batch_fingerprint(batch)
    report_phase("Checking action batch fingerprint")
    fingerprints = gather_rank_records({"batch_sha256": signature}, device)
    if any(row["batch_sha256"] != signature for row in fingerprints):
        raise ValueError("Both replicas must use the same prepared action batch")

    reference_blocks, reference_wrappers, weight_hashes = [], [], []
    for index in selected:
        report_phase(f"Loading reference layer {index}")
        reference, fingerprint = make_reference(checkpoint, index, layers[index].mlp, device, compute_dtype=torch.float32)
        wrapper = ActionPolicyMoe(reference, index)
        layers[index].mlp = wrapper
        reference_blocks.append(reference)
        reference_wrappers.append(wrapper)
        weight_hashes.append(fingerprint)
    report_phase("Reference forward")
    reference_loss, skipped = action_loss(policy, batch)
    report_phase("Reference backward")
    staged_gradients = {index: {} for index in selected} if offload_reference else {}
    with ExitStack() as hooks:
        if offload_reference:
            report_phase("Moving reference gradients to CPU during backward")
            for index, reference in zip(selected, reference_blocks, strict=True):
                for name, parameter in reference.named_parameters():
                    if parameter.requires_grad:
                        handle = parameter.register_post_accumulate_grad_hook(
                            partial(stage_reference_gradient, staged_gradients[index], name))
                        hooks.callback(handle.remove)
        reference_loss.backward()
    reference_loss = reference_loss.detach()
    report_phase(f"Single-device reference action loss: {reference_loss.item():.8g}")
    peak_through_reference = torch.cuda.max_memory_allocated(device)
    allocated_after_reference = torch.cuda.memory_allocated(device)
    reference_gradient_cpu_bytes = sum(gradient.numel() * gradient.element_size()
                                       for gradients in staged_gradients.values() for gradient in gradients.values())
    if offload_reference:
        report_phase("Moving reference weights to CPU")
        for reference in reference_blocks:
            reference.cpu()
    allocated_after_staging = torch.cuda.memory_allocated(device)
    peak_through_staging = torch.cuda.max_memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    parallel_blocks, wrappers = [], []
    for index, reference in zip(selected, reference_blocks, strict=True):
        report_phase(f"Building EP shard for layer {index}")
        wrapper = install_ep_shard(layers, index, reference, device, expert_compute, sync_input_gradients,
                                   overlap_shared_with_counts=overlap_shared_with_counts)
        parallel_blocks.append(wrapper.block)
        wrappers.append(wrapper)
        report_phase(f"EP shard ready for layer {index}")

    report_phase("EP forward")
    ep_loss, _ = action_loss(policy, batch)
    report_phase(f"EP backward, action loss {ep_loss.item():.8g}")
    # The all-gather backward sums gradients across replicas of the same objective.
    (ep_loss / world).backward()
    report_phase("EP backward complete")
    for index, parallel in zip(selected, parallel_blocks, strict=True):
        report_phase(f"Summing replicated gradients for layer {index}")
        parallel.sum_replicated_gradients()
    peak_ep = torch.cuda.max_memory_allocated(device)

    layer_records = []
    for index, reference, parallel, ref_wrapper, wrapper in zip(
        selected, reference_blocks, parallel_blocks, reference_wrappers, wrappers, strict=True,
    ):
        report_phase(f"Checking gradients and SGD update for layer {index}")
        if offload_reference:
            # Keep the reference update and numerical comparison on the same device as EP.
            reference.to(device)
            gradients = staged_gradients.pop(index)
            for name, parameter in reference.named_parameters():
                if name in gradients:
                    parameter.grad = gradients.pop(name).to(device)
        reference_grads = gradient_report(index, reference)
        parallel_grads = gradient_report(index, parallel)
        checks = Checks()
        gradient_l2, gradient_budgets = compare_gradients(reference, parallel, checks)
        expected = dict(reference.named_parameters())
        for block in (reference, parallel):
            torch.optim.SGD(block.parameters(), lr=LEARNING_RATE, foreach=False).step()
        for name, parameter in parallel.named_parameters():
            role = parameter_role(name)
            budget = gradient_budgets[name]
            checks.compare(f"{role}_after_sgd", name, parameter, expected[name], {
                "atol": LEARNING_RATE * budget, "rtol": PARAMETER_ROUNDING_RTOL if budget else 0,
            })
        layer_records.append({
            "layer": index, "tokens_by_rank": wrapper.tokens_by_rank,
            "input_activation_max_abs": (wrapper.input_activation.float() - ref_wrapper.input_activation.float()).abs().max().item(),
            "output_fp32_max_abs": (wrapper.output_fp32 - ref_wrapper.output_fp32).abs().max().item(),
            "output_cast_different_elements": (wrapper.output_activation != ref_wrapper.output_activation).sum().item(),
            "reference_gradients": reference_grads, "ep_gradients": parallel_grads,
            "max_abs": checks.max_abs, "max_gradient_relative_l2_by_role": gradient_l2,
            "failure_count": len(checks.failures), "first_failures": checks.failures[:4],
        })
        if offload_reference:
            del expected
            reference.zero_grad(set_to_none=True)
            reference.cpu()
    loss_checks = Checks()
    loss_checks.compare("action_loss", "action_loss", ep_loss, reference_loss, LOSS_TOLERANCE)
    report_phase("Gathering comparison results")
    ranks = gather_rank_records({
        "rank": rank, "gpu": torch.cuda.get_device_name(device), "reference_action_loss": reference_loss.item(),
        "ep_action_loss": ep_loss.item(), "loss_failures": loss_checks.failures, "layers": layer_records,
        "peak_through_reference_mib": peak_through_reference / 1024**2,
        "allocated_after_reference_mib": allocated_after_reference / 1024**2,
        "allocated_after_reference_staging_mib": allocated_after_staging / 1024**2,
        "reference_gradient_cpu_mib": reference_gradient_cpu_bytes / 1024**2,
        "peak_ep_mib": peak_ep / 1024**2,
        "peak_allocated_mib": max(peak_through_staging, torch.cuda.max_memory_allocated(device)) / 1024**2,
    }, device)
    passed = all(not row["loss_failures"] and all(not layer["failure_count"] for layer in row["layers"])
                 for row in ranks)
    if rank == 0:
        print(json.dumps({
            "kind": "lingbot_native_action_ep", "status": "PASS" if passed else "FAIL",
            "backend": dist.get_backend(), "world_size": world, "batch_sha256": signature,
            "valid_action_elements": batch["joint_mask"].sum().item(), "noise_seed": SEED, "flow_time": 0.5,
            "layer_weights_sha256": weight_hashes, "selected_layers": selected,
            "policy_dtype": "bfloat16", "selected_moe_dtype": "float32", "expert_compute": expert_compute,
            "reference_layout": "same_token_chunks_and_topk_slot_reduction",
            "reference_offloaded_between_checks": offload_reference,
            "reference_gradients_offloaded_during_backward": offload_reference,
            "sync_input_gradients": sync_input_gradients,
            "overlap_shared_with_counts": overlap_shared_with_counts,
            "replicated_loss_scaling": 1 / world,
            "sgd_learning_rate": LEARNING_RATE, "skipped_auxiliary_losses": skipped,
            "loss_tolerance": LOSS_TOLERANCE,
            "gradient_max_rtol": GRADIENT_MAX_RTOL, "gradient_max_floor": GRADIENT_MAX_FLOOR,
            "gradient_l2_rtol": GRADIENT_L2_RTOL, "gradient_l2_rms_floor": GRADIENT_L2_RMS_FLOOR,
            "parameter_rounding_rtol": PARAMETER_ROUNDING_RTOL, "ranks": ranks,
        }), flush=True)
    if passed and profile_steps:
        profile_ep_training(policy, batch, wrappers, device, profile_steps)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_native_batch_args(parser)
    parser.add_argument("--expert-compute", choices=("segments", "batched"), default="segments")
    parser.add_argument("--moe-layers", type=int, default=2,
                        help="Number of final native action MoE layers to replace and train (default: 2)")
    parser.add_argument("--offload-reference", action="store_true",
                        help="Stage reference gradients on CPU during backward and weights after backward")
    parser.add_argument("--sync-input-gradients", action="store_true",
                        help="Combine EP input-gradient shards in FP32 before the replicated policy backward")
    parser.add_argument("--overlap-shared-with-counts", action="store_true",
                        help="Run the shared expert while asynchronous routing counts are being exchanged")
    parser.add_argument("--profile-steps", type=int, default=0,
                        help="Capture this many EP-only training steps for Nsight after correctness checks")
    parser.add_argument("--profile-from", type=Path,
                        help="Reuse a passing native EP run.log and load only EP shards on CUDA")
    parser.add_argument("--profile-abba-from", type=Path,
                        help="Use this verified B log for an A/B/B/A capture in one model load")
    args = parser.parse_args()
    if args.moe_layers < 1:
        parser.error("--moe-layers must be positive")
    if args.profile_steps < 0:
        parser.error("--profile-steps must be nonnegative")
    verified_run = verified_candidate = None
    if args.profile_abba_from is not None:
        if args.profile_from is None or not args.profile_steps or args.profile_steps % len(ABBA_ORDER):
            parser.error("--profile-abba-from requires --profile-from and a positive multiple of four profile steps")
    if args.profile_from is not None:
        if not args.profile_steps:
            parser.error("--profile-from requires positive --profile-steps")
        try:
            verified_run = read_verified_run(args.profile_from)
            if args.profile_abba_from is not None:
                verified_candidate = read_verified_run(args.profile_abba_from)
                verify_profile_pair(verified_run, verified_candidate)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(f"Could not load verified native EP settings: {exc}")
    if os.environ.get("WORLD_SIZE") != "2" or torch.cuda.device_count() != 2:
        parser.error("Launch two torchrun ranks with two visible CUDA devices")
    torch.set_num_threads(1)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=8), device_id=device)
    try:
        rank = dist.get_rank()
        # Do not hold two concurrent host-side full checkpoint loads in memory.
        for loader_rank in range(2):
            if rank == loader_rank:
                print(f"Rank {rank} is loading the frozen policy and action batch", flush=True)
                policy, layers, moe_layers, batch, checkpoint = load_native_batch(args, device)
            dist.barrier()
        if args.moe_layers > len(moe_layers):
            parser.error(f"--moe-layers={args.moe_layers} exceeds the {len(moe_layers)} native MoE layers")
        selected = moe_layers[-args.moe_layers:]
        report_phase(f"Checking native MoE layers {selected} ({len(selected)} of {len(moe_layers)})")
        freeze_earlier_moe_calls(layers, moe_layers, selected[0])
        torch.cuda.reset_peak_memory_stats(device)
        faulthandler.dump_traceback_later(120, repeat=True)
        if verified_run is not None:
            profile_verified_ep(policy, layers, selected, batch, checkpoint, device, args.expert_compute,
                                args.sync_input_gradients, args.profile_steps, verified_run,
                                overlap_shared_with_counts=args.overlap_shared_with_counts,
                                verified_candidate=verified_candidate)
        elif not compare_ep_step(policy, layers, selected, batch, checkpoint, device, args.expert_compute,
                               offload_reference=args.offload_reference, sync_input_gradients=args.sync_input_gradients,
                               overlap_shared_with_counts=args.overlap_shared_with_counts,
                               profile_steps=args.profile_steps):
            raise SystemExit(1)
    except torch.OutOfMemoryError:
        traceback.print_exc()
        sys.stderr.flush()
        # The peer may already be in an NCCL collective. Let torchrun observe this
        # worker failure immediately instead of blocking in process-group shutdown.
        os._exit(1)
    finally:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
