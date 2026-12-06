"""CPU-first checks for the sparse MoE reference and optional upstream eager parity."""

import argparse
import ast
import hashlib
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from scripts.moe.reference import MoeConfig, SparseMoeReference


def check_router(device):
    for activation, normalize in (("sigmoid", True), ("softmax", False)):
        config = MoeConfig(
            hidden_size=2,
            num_experts=4,
            top_k=2,
            routed_intermediate_size=3,
            shared_intermediate_size=3,
            router_activation=activation,
            norm_topk_prob=normalize,
            routed_scaling_factor=2.0,
        )
        model = SparseMoeReference(config).to(device).eval()
        model.gate.weight.copy_(torch.tensor([[-2, 0], [0, 0], [2, 0], [1, 0]], device=device))
        tokens = torch.tensor([[1.0, 0.0]], device=device)
        _, original_ids, _ = model.route(tokens)
        torch.testing.assert_close(original_ids, torch.tensor([[2, 3]], device=device))

        model.e_score_correction_bias[0] = 1.0
        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            logits, expert_ids, weights = model.route(tokens)
        torch.testing.assert_close(logits, torch.tensor([[-2.0, 0.0, 2.0, 1.0]], device=device))
        torch.testing.assert_close(expert_ids, torch.tensor([[0, 2]], device=device))

        original_logits = (-2, 0, 2, 1)
        if activation == "sigmoid":
            scores = [1 / (1 + math.exp(-value)) for value in original_logits]
        else:
            denominator = sum(math.exp(value) for value in original_logits)
            scores = [math.exp(value) / denominator for value in original_logits]
        normalizer = scores[0] + scores[2] if normalize else 1.0
        expected = torch.tensor([[2 * scores[0] / normalizer, 2 * scores[2] / normalizer]], device=device)
        torch.testing.assert_close(weights, expected, atol=1e-7, rtol=1e-6)
        print(f"PASS router/{activation}: topk={expert_ids.tolist()} weights={weights.tolist()}")


def dense_reference(model, hidden):
    config = model.config
    tokens = hidden.reshape(-1, config.hidden_size)
    logits = tokens.float() @ model.gate.weight.float().T
    if config.router_activation == "sigmoid":
        scores = 1 / (1 + (-logits).exp())
    else:
        exp_scores = (logits - logits.amax(dim=-1, keepdim=True)).exp()
        scores = exp_scores / exp_scores.sum(dim=-1, keepdim=True)

    by_score = (scores + model.e_score_correction_bias).argsort(dim=-1, descending=True)
    selected = by_score[:, :config.top_k]
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, selected, True)
    dense_weights = scores.masked_fill(~mask, 0)
    if config.norm_topk_prob:
        dense_weights = dense_weights / (dense_weights.sum(dim=-1, keepdim=True) + 1e-20)
    dense_weights = (dense_weights * config.routed_scaling_factor).to(hidden.dtype)

    def dense_mlp(expert):
        gate = tokens @ expert.gate_proj.weight.T
        up = tokens @ expert.up_proj.weight.T
        return ((gate * gate.sigmoid()) * up) @ expert.down_proj.weight.T

    expert_outputs = torch.stack([dense_mlp(expert) for expert in model.experts], dim=1)
    routed = (expert_outputs.float() * dense_weights.float().unsqueeze(-1)).sum(dim=1)
    shared = dense_mlp(model.shared_expert)
    if config.use_shared_expert_gate:
        shared = shared * (tokens @ model.shared_expert_gate.weight.T).sigmoid()
    output = routed.to(hidden.dtype) + shared
    return output.reshape_as(hidden), logits, mask, dense_weights


def load_upstream_eager(path):
    """Load the three eager class definitions without importing optional CUDA operators."""
    data = path.read_bytes()
    source = ast.parse(data, filename=str(path))
    class_names = {"Qwen2MoeRoutedExpertMLP", "Qwen2MoeSharedExpertMLP", "Qwen2TokenMoeBlock"}
    classes = [node for node in source.body if isinstance(node, ast.ClassDef) and node.name in class_names]
    if {node.name for node in classes} != class_names:
        raise ValueError(f"Expected LingBot MoE classes in {path}")
    namespace = {"torch": torch, "nn": nn, "F": F, "ACT2FN": {"silu": F.silu}}
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), "exec"), namespace)
    print(f"source={path} sha256={hashlib.sha256(data).hexdigest()}")
    return namespace["Qwen2TokenMoeBlock"]


def check_upstream(eager_class, model, hidden, actual, logits, *, atol=1e-6, rtol=1e-5):
    config = model.config
    eager_config = SimpleNamespace(
        hidden_size=config.hidden_size,
        hidden_act="silu",
        num_experts=config.num_experts,
        num_experts_per_tok=config.top_k,
        moe_intermediate_size=config.routed_intermediate_size,
        shared_expert_intermediate_size=config.shared_intermediate_size,
        router_activation=config.router_activation,
        norm_topk_prob=config.norm_topk_prob,
        routed_scaling_factor=config.routed_scaling_factor,
        use_shared_expert_gate=config.use_shared_expert_gate,
        _moe_implementation="eager",
    )
    # Match the same cases and weights whether or not --source is provided.
    with torch.random.fork_rng(devices=[]):
        eager_model = eager_class(eager_config).to(device=hidden.device, dtype=hidden.dtype).eval()
    eager_model.load_state_dict(model.state_dict())
    eager_output, eager_logits = eager_model(hidden)
    torch.testing.assert_close(eager_logits, logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(eager_output, actual, atol=atol, rtol=rtol)
    return (eager_output - actual).abs().max().item() if actual.numel() else 0.0


def check_forward(name, config, hidden, eager_class=None, skew=False):
    model = SparseMoeReference(config).to(device=hidden.device, dtype=hidden.dtype).eval()
    if skew:
        model.e_score_correction_bias[: config.top_k] = 2.0

    rows_per_expert = [0] * config.num_experts

    def count_expert_rows(expert_id):
        def count(_module, inputs, _output):
            rows_per_expert[expert_id] += inputs[0].shape[0]

        return count

    hooks = [expert.register_forward_hook(count_expert_rows(i)) for i, expert in enumerate(model.experts)]
    try:
        actual, logits = model(hidden)
    finally:
        for hook in hooks:
            hook.remove()

    expected, expected_logits, expected_mask, expected_weights = dense_reference(model, hidden)
    _, selected, weights = model.route(hidden.reshape(-1, config.hidden_size))
    actual_mask = torch.zeros_like(expected_mask).scatter_(1, selected, True)
    torch.testing.assert_close(actual_mask, expected_mask)
    torch.testing.assert_close(logits, expected_logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(weights, expected_weights.gather(1, selected), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    if rows_per_expert != expected_mask.sum(dim=0).tolist():
        raise AssertionError(f"{name}: expert row counts do not match the routing mask")

    num_tokens = hidden.shape[0] * hidden.shape[1]
    if sum(rows_per_expert) != num_tokens * config.top_k:
        raise AssertionError(f"{name}: expected exactly N*K expert invocations by token row")
    if skew and rows_per_expert != [num_tokens] * config.top_k + [0] * (config.num_experts - config.top_k):
        raise AssertionError(f"{name}: expected all rows to route to the same Top-k experts")

    dense_error = (actual - expected).abs().max().item() if actual.numel() else 0.0
    eager_report = ""
    if eager_class is not None:
        eager_error = check_upstream(eager_class, model, hidden, actual, logits)
        eager_report = f" upstream_eager_max_abs={eager_error:.3e}"
    active_experts = sum(count > 0 for count in rows_per_expert)
    print(
        f"PASS forward/{name}: tokens={num_tokens} routes={sum(rows_per_expert)} "
        f"active_experts={active_experts}/{config.num_experts} dense_max_abs={dense_error:.3e}{eager_report}"
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="trusted local qwen2_action_expert.py for eager parity")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    print(f"torch={torch.__version__} torch_cuda_build={torch.version.cuda} device={device} seed=2026 dtype=float32")
    eager_class = load_upstream_eager(args.source) if args.source else None

    check_router(device)
    full = MoeConfig()
    check_forward("32x4-config", full, torch.randn(2, 3, full.hidden_size, device=device), eager_class)

    small = replace(full, hidden_size=16, routed_intermediate_size=12, shared_intermediate_size=20)
    hidden = torch.randn(5, 2, small.hidden_size, device=device).transpose(0, 1)
    check_forward("skewed", small, hidden, eager_class, skew=True)
    alternative = replace(small, router_activation="softmax", norm_topk_prob=False, use_shared_expert_gate=True)
    check_forward("softmax-shared-gate", alternative, hidden, eager_class)
    check_forward("empty", small, hidden[:, :0], eager_class)
    print("All checks passed.")


if __name__ == "__main__":
    main()
