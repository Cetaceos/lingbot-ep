"""Small single-device SiLU MoE reference with LingBot-VLA routing semantics."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MoeConfig:
    hidden_size: int = 768
    num_experts: int = 32
    top_k: int = 4
    routed_intermediate_size: int = 512
    shared_intermediate_size: int = 704
    router_activation: str = "sigmoid"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 4.0
    use_shared_expert_gate: bool = False

    def __post_init__(self):
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        if min(self.hidden_size, self.routed_intermediate_size, self.shared_intermediate_size) <= 0:
            raise ValueError("hidden and intermediate sizes must be positive")
        if self.router_activation not in ("sigmoid", "softmax"):
            raise ValueError("router_activation must be sigmoid or softmax")


class ExpertMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(tokens)) * self.up_proj(tokens))


class MoeBlock(nn.Module):
    """Routing and shared expert used by both single-device and sharded blocks."""

    def __init__(self, config: MoeConfig, local_expert_ids: tuple[int, ...] | None = None):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(config.num_experts))
        expert_ids = range(config.num_experts) if local_expert_ids is None else local_expert_ids
        experts = {
            str(expert_id): ExpertMLP(config.hidden_size, config.routed_intermediate_size)
            for expert_id in expert_ids
        }
        if local_expert_ids is None:
            self.experts = nn.ModuleList(experts.values())
        else:
            self.experts = nn.ModuleDict(experts)
        self.shared_expert = ExpertMLP(config.hidden_size, config.shared_intermediate_size)
        if config.use_shared_expert_gate:
            self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def route(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return FP32 logits, selected expert IDs, and weights for flattened tokens."""
        with torch.amp.autocast(tokens.device.type, enabled=False):
            logits = F.linear(tokens.float(), self.gate.weight.float())
        if self.config.router_activation == "sigmoid":
            scores = logits.sigmoid()
        else:
            scores = logits.softmax(dim=-1)

        # Correction bias affects the selection only.
        chosen = (scores + self.e_score_correction_bias).topk(self.config.top_k, dim=-1).indices
        weights = scores.gather(1, chosen)
        if self.config.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.config.routed_scaling_factor
        return logits, chosen, weights.to(tokens.dtype)

    def shared_output(self, tokens: torch.Tensor) -> torch.Tensor:
        output = self.shared_expert(tokens)
        if self.config.use_shared_expert_gate:
            output = output * self.shared_expert_gate(tokens).sigmoid()
        return output


class SparseMoeReference(MoeBlock):
    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, hidden_size = hidden_states.shape
        tokens = hidden_states.reshape(batch_size * sequence_length, hidden_size)
        logits, chosen, weights = self.route(tokens)

        # Each match identifies a token row and its Top-k slot for this expert.
        # Accumulate in FP32 for low-precision inputs before adding the shared expert.
        accumulation_dtype = torch.promote_types(tokens.dtype, torch.float32)
        routed = tokens.new_zeros(tokens.shape, dtype=accumulation_dtype)
        for expert_id, expert in enumerate(self.experts):
            token_rows, slots = torch.where(chosen == expert_id)
            if token_rows.numel() == 0:
                continue
            expert_output = expert(tokens.index_select(0, token_rows)).to(accumulation_dtype)
            expert_weights = weights[token_rows, slots].to(accumulation_dtype)
            routed.index_add_(0, token_rows, expert_output * expert_weights.unsqueeze(1))

        output = routed.to(tokens.dtype) + self.shared_output(tokens)
        return output.reshape_as(hidden_states), logits
