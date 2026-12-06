"""Capture an action MoE layer's actual inputs during official open-loop evaluation."""

import argparse
import os
import runpy
import sys
from pathlib import Path

import torch

from scripts.inputs.export_moe_layer import Shards, index_digest, read_layer_tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="path to the evaluator's hf_ckpt directory")
    parser.add_argument("--data", type=Path, required=True, help="validation trajectories for the official evaluator")
    parser.add_argument("--robot", required=True, help="official robot config name, e.g. robotwin")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--samples", type=int, default=8, help="maximum number of captured MoE forwards")
    parser.add_argument("--samples-per-infer", type=int, default=2, help="maximum captured layers per observation")
    parser.add_argument("--min-observations", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("eval_args", nargs=argparse.REMAINDER, help="after --, pass additional evaluator flags")
    args = parser.parse_args()
    if min(args.samples, args.samples_per_infer, args.min_observations) < 1 or args.layer < 0:
        parser.error("sample limits must be positive and layer nonnegative")
    if args.samples < args.min_observations:
        parser.error("samples must be at least min-observations")
    extra_args = [flag for flag in args.eval_args if flag != "--"]
    if any(flag.partition("=")[0] in {"--model_path", "--policy", "--use_compile", "--data_path", "--robo_name"}
           for flag in extra_args):
        parser.error("Set model/data/robot through capture options and leave evaluator compile disabled")
    repo = args.repo.resolve()
    checkpoint, data = args.checkpoint.resolve(), args.data.resolve()
    entry = repo / "scripts" / "open_loop_eval.py"
    if not entry.is_file() or not data.is_dir():
        parser.error(f"Expected the official evaluator at {entry} and local validation data at {data}")
    shards = Shards(checkpoint)
    try:
        index = shards.index()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    missing = sorted(shard for shard in set(index["weight_map"].values()) if not (checkpoint / shard).is_file())
    if missing:
        parser.error(f"The full evaluator requires all checkpoint shards. Missing: {', '.join(missing)}")
    training_config = checkpoint.parent.parent.parent / "lingbotvla_cli.yaml"
    if not training_config.is_file():
        parser.error(f"The official evaluator expects its training config at {training_config}")
    try:
        _, weights_digest, _ = read_layer_tensors(shards, index, args.layer, keep_weights=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server

    inputs, infer_ids, handles, routing = [], [], [], {}
    original = LingbotVLAv2Server.__init__
    original_infer = LingbotVLAv2Server.infer
    active_call = None
    next_call = 0

    def infer(server, *positional, **kwargs):
        nonlocal active_call, next_call
        previous_call = active_call
        active_call = next_call
        next_call += 1
        try:
            return original_infer(server, *positional, **kwargs)
        finally:
            active_call = previous_call

    def initialize(server, *positional, **kwargs):
        original(server, *positional, **kwargs)
        layers = server.vla.model.qwenvl_with_expert.qwen_expert.model.layers
        block = layers[args.layer].mlp
        routing.update(
            top_k=block.top_k, router_activation=block._router_activation,
            norm_topk_prob=block.norm_topk_prob, routed_scaling_factor=block.routed_scaling_factor,
            use_shared_expert_gate=block._use_shared_expert_gate,
        )

        def capture(_module, positional_inputs):
            if (active_call is not None and len(inputs) < args.samples
                    and infer_ids.count(active_call) < args.samples_per_infer):
                inputs.append(positional_inputs[0].detach().to("cpu", copy=True))
                infer_ids.append(active_call)

        handles.append(block.register_forward_pre_hook(capture))

    def save_capture():
        if inputs:
            temporary = output_path.with_suffix(output_path.suffix + ".tmp")
            torch.save({
                "origin": "official_open_loop", "inputs": inputs, "layer": args.layer,
                "checkpoint": str(checkpoint), "index_sha256": index_digest(index),
                "layer_weights_sha256": weights_digest,
                "routing_config": routing, "dataset": str(data), "robot": args.robot,
                "eval_args": evaluator_args, "capture_input_dtype": str(inputs[0].dtype),
                "infer_ids": infer_ids,
            }, temporary)
            temporary.replace(output_path)
            print(f"Saved {len(inputs)} real forwards from {len(set(infer_ids))} observations to {output_path}", flush=True)

    evaluator_args = [
        "--model_path", str(checkpoint), "--data_path", str(data), "--robo_name", args.robot,
        "--policy", "qwen3vl", "--use_bf16", "--save_plot_path", str(output_path.parent / "open_loop"),
        *extra_args,
    ]
    LingbotVLAv2Server.__init__ = initialize
    LingbotVLAv2Server.infer = infer
    previous_argv = sys.argv
    previous_cwd = Path.cwd()
    sys.argv = [str(entry), *evaluator_args]
    try:
        os.chdir(repo)
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        os.chdir(previous_cwd)
        sys.argv = previous_argv
        LingbotVLAv2Server.__init__ = original
        LingbotVLAv2Server.infer = original_infer
        for handle in handles:
            handle.remove()
        save_capture()
    if len(set(infer_ids)) < args.min_observations:
        raise RuntimeError(
            f"Captured {len(set(infer_ids))} inference observations, expected {args.min_observations}. "
            "Check that the selected trajectories exist and contain enough evaluable observations."
        )


if __name__ == "__main__":
    main()
