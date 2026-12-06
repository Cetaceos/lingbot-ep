"""Build a one-GPU action-loss reference through the native LingBot policy."""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.inputs.export_moe_layer import export_layer
from scripts.moe.reference import MoeConfig, SparseMoeReference


SEED = 4101
FLOAT_INPUTS = ("images", "state", "actions")
BATCH_KEYS = (*FLOAT_INPUTS, "img_masks", "lang_tokens", "lang_masks", "image_grid_thw", "joint_mask", "action_is_pad")


def prepare_batch(server, item, device):
    item = dict(item)
    transform = server.vla.feature_transform
    for key in transform.org_features["images"]:
        image = item[key]
        if image.is_floating_point() and image.max().item() <= 1:
            image = (image * 255).round()
        item[key] = image.clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous()
    for key in transform.org_features["actions"]:
        if item[key].ndim == 1:
            item[key] = item[key].unsqueeze(-1)
    for key in transform.org_features["states"]:
        if item[key].ndim == 0:
            item[key] = item[key].unsqueeze(-1)
    server.resize_image(item)
    tensors = transform.apply(item, policy_eval=False)
    batch = {key: tensors[key].unsqueeze(0).to(device) for key in BATCH_KEYS}
    for key in FLOAT_INPUTS:
        batch[key] = batch[key].to(torch.bfloat16)
    batch["image_grid_thw"] = batch["image_grid_thw"].long()
    mask = batch["joint_mask"].bool() & ~batch["action_is_pad"].bool().unsqueeze(-1)
    if mask.shape != batch["actions"].shape or not mask.any().item():
        raise ValueError("Expected a nonempty joint and padding mask shaped like the action targets")
    if not torch.isfinite(batch["actions"][mask]).all().item():
        raise ValueError("Non-finite action targets in the RoboTwin sample")
    batch["joint_mask"] = mask
    noise = torch.randn(batch["actions"].shape, generator=torch.Generator().manual_seed(SEED))
    batch["noise"] = noise.to(device=device, dtype=batch["actions"].dtype)
    batch["time"] = torch.full((1,), 0.5, device=device, dtype=batch["actions"].dtype)
    return batch


def action_loss(policy, batch):
    action_model = policy.model
    zero = batch["actions"].new_zeros((), dtype=torch.float32)
    skipped = []

    def skip_depth_loss(*args, **kwargs):
        return zero, zero, None, None

    def skip_video_loss(*args, **kwargs):
        return zero, None, {}

    with ExitStack() as stack:
        # This batch has action targets only. Leave the auxiliary query embeddings,
        # attention masks, and configuration intact, and skip just the loss heads.
        if getattr(action_model.config, "align_params", None):
            stack.enter_context(patch.object(action_model, "depth_emb_forward", skip_depth_loss))
            skipped.append("depth_alignment")
            if getattr(action_model, "use_future_video", False):
                stack.enter_context(patch.object(action_model, "video_emb_forward", skip_video_loss))
                skipped.append("future_video_alignment")
        stack.enter_context(torch.autocast(device_type="cuda", dtype=torch.bfloat16))
        result = policy(**batch)
    if not isinstance(result, tuple) or len(result) < 2 or not isinstance(result[1], torch.Tensor):
        raise TypeError("Expected the official policy forward to return its scalar action loss as its second item")
    loss = result[1].float()
    if loss.ndim != 0 or not torch.isfinite(loss).item():
        raise ValueError("The native action loss must be a finite scalar")
    return loss, skipped


def make_reference(checkpoint, layer_id, native, device, *, compute_dtype=None):
    bundle = export_layer(str(checkpoint), layer_id, config_path=None)
    config = dict(bundle["config"])
    config.update(top_k=native.top_k, norm_topk_prob=native.norm_topk_prob,
                  router_activation=native._router_activation, routed_scaling_factor=native.routed_scaling_factor,
                  use_shared_expert_gate=native._use_shared_expert_gate)
    reference = SparseMoeReference(MoeConfig(**config))
    reference.load_state_dict(bundle["weights"], strict=True)
    reference.to(device=device, dtype=compute_dtype or native.gate.weight.dtype)
    return reference, bundle["layer_weights_sha256"]


def gradient_report(layer_id, block):
    gradients = [parameter.grad.detach().float() for parameter in block.parameters() if parameter.grad is not None]
    if not gradients or not all(torch.isfinite(gradient).all().item() for gradient in gradients):
        raise RuntimeError(f"Layer {layer_id} is missing finite action-loss gradients")
    maximum = max(gradient.abs().max().item() for gradient in gradients)
    if maximum == 0:
        raise RuntimeError(f"Layer {layer_id} received only zero gradients")
    return {"layer": layer_id, "gradient_tensors": len(gradients), "gradient_max_abs": maximum}


def add_native_batch_args(parser):
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--norm-path", type=Path, required=True)
    parser.add_argument("--dataset-index", type=int, default=0)


def load_native_batch(args, device):
    repo, checkpoint, data, norm = (getattr(args, name).resolve() for name in ("repo", "checkpoint", "data", "norm_path"))
    if not (repo / "deploy" / "lingbot_vla_v2_policy.py").is_file() or not norm.is_file():
        raise ValueError("Expected a local LingBot checkout and its RoboTwin normalization statistics")
    if not (checkpoint / "model.safetensors.index.json").is_file() or not (data / "meta" / "info.json").is_file():
        raise ValueError("Expected the local RoboTwin Hugging Face checkpoint and converted dataset")
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lingbotvla.data.vla_data.base_dataset import LeRobotDataset

    server = LingbotVLAv2Server(path_to_pi_model=str(checkpoint), robot_norm_path=str(norm),
                                use_bf16=True, chunk_ret=True, use_compile=False)
    server.reset("robotwin")
    policy = server.vla.eval().requires_grad_(False)
    flow = policy.model.qwenvl_with_expert
    layers = flow.qwen_expert.model.layers
    moe_layers = [i for i, layer in enumerate(layers) if hasattr(layer.mlp, "experts")]
    metadata = LeRobotDatasetMetadata(data.name, root=data)
    transform = policy.feature_transform
    timestamps = {key: [i / metadata.fps for i in range(policy.config.chunk_size)]
                  for key in transform.org_features["actions"]}
    dataset = LeRobotDataset(data.name, root=data, delta_timestamps=timestamps)
    if not 0 <= args.dataset_index < len(dataset):
        raise ValueError("Dataset index is outside the converted trajectories")
    batch = prepare_batch(server, dataset[args.dataset_index], device)
    if len(moe_layers) < 2:
        raise RuntimeError("Expected at least two MoE sublayers in the native action stack")
    torch.set_float32_matmul_precision("highest")
    return policy, layers, moe_layers, batch, checkpoint


def freeze_earlier_moe_calls(layers, moe_layers, first_selected):
    for index in moe_layers:
        if index < first_selected:
            block = layers[index].mlp
            block.forward = torch.no_grad()(block.forward)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_native_batch_args(parser)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one CUDA GPU to the native reference")
    torch.set_num_threads(1)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    policy, layers, moe_layers, batch, checkpoint = load_native_batch(args, device)
    selected = moe_layers[-2:]
    print(json.dumps({"kind": "native_action_batch", "sample": args.dataset_index,
                      "selected_layers": selected, "valid_action_elements": batch["joint_mask"].sum().item(),
                      "shapes": {key: list(value.shape) for key, value in batch.items()}}), flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        native_loss, skipped_auxiliary_losses = action_loss(policy, batch)
    print(f"Native action loss before replacing the selected MoEs: {native_loss.item():.8g}", flush=True)
    freeze_earlier_moe_calls(layers, moe_layers, selected[0])
    fingerprints = []
    for index in selected:
        layers[index].mlp, fingerprint = make_reference(checkpoint, index, layers[index].mlp, device)
        fingerprints.append(fingerprint)
    reference_loss, _ = action_loss(policy, batch)
    print(f"Native action loss with sparse reference MoEs: {reference_loss.item():.8g}", flush=True)
    tolerance = {"atol": 0.005, "rtol": 0.02}
    torch.testing.assert_close(reference_loss.detach(), native_loss, **tolerance)
    reference_loss.backward()
    gradients = [gradient_report(index, layers[index].mlp) for index in selected]
    print(json.dumps({
        "kind": "lingbot_native_action_loss", "status": "PASS", "sample": args.dataset_index,
        "device": torch.cuda.get_device_name(device), "dtype": "bfloat16", "noise_seed": SEED, "flow_time": 0.5,
        "native_action_loss": native_loss.item(), "reference_action_loss": reference_loss.item(),
        "loss_tolerance": tolerance, "layer_weights_sha256": fingerprints, "gradients": gradients,
        "skipped_auxiliary_losses": skipped_auxiliary_losses,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
    }), flush=True)


if __name__ == "__main__":
    main()
