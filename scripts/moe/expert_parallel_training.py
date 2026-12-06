"""Training baseline for a token-sharded MoE with replicated router and shared expert."""

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single

from scripts.moe.batched_experts import compute_padded_experts, pack_expert_weights
from scripts.moe.expert_parallel import ExpertParallelMoe


def parameter_role(name: str) -> str:
    if name.startswith("experts."):
        return "routed_experts"
    if name.startswith("gate."):
        return "router"
    return "shared_expert"


class TrainableExpertParallelMoe(ExpertParallelMoe):
    def __init__(self, config, group=None, *, expert_order=None, expert_compute="segments",
                 overlap_shared_with_counts=False):
        if expert_compute not in ("segments", "batched"):
            raise ValueError("Training expert_compute must be segments or batched")
        super().__init__(config, group, local_compute="segments", expert_order=expert_order)
        self.expert_compute = expert_compute
        self.overlap_shared_with_counts = overlap_shared_with_counts

    def forward(self, hidden_states, *, mark_stage=None):
        # Keep training collectives in the graph even when the upstream activations are frozen.
        if torch.is_grad_enabled() and not hidden_states.requires_grad:
            hidden_states = hidden_states.detach().requires_grad_(True)
        compute = self._compute_batched_experts if self.expert_compute == "batched" else None
        return self._forward(hidden_states, mark_stage=mark_stage, compute_segments=compute,
                             overlap_shared_with_counts=self.overlap_shared_with_counts)

    def _compute_batched_experts(self, received, counts, counts_by_source):
        if received.size(0) == 0:
            return received  # Preserve the backward collective for an empty expert rank.

        totals = [sum(counts_by_source[slot::self.experts_per_rank]) for slot in range(self.experts_per_rank)]
        # Pack current trainable parameters on every forward. Skipped experts retain grad=None.
        active = [expert for expert, total in zip(self.experts.values(), totals, strict=True) if total]
        weights = pack_expert_weights(active)
        expert_slots = counts.sum(dim=0).ne(0).cumsum(0) - 1
        return compute_padded_experts(received, counts, expert_slots, max(totals), weights)

    def _exchange(self, output, inputs, output_splits, input_splits):
        if not torch.is_grad_enabled():
            return super()._exchange(output, inputs, output_splits, input_splits)
        # PyTorch's backward reverses the two split lists on the same process group.
        return all_to_all_single(output, inputs, output_splits, input_splits, group=self.group)

    def _compute_expert_segments(self, received, counts):
        if not torch.is_grad_enabled():
            return super()._compute_expert_segments(received, counts)
        if received.size(0) == 0:
            return received  # Keep Dispatch in the backward graph on an empty expert rank.

        inputs = received.split(counts, dim=0)
        outputs = list(inputs)
        for local_id, expert in enumerate(self.experts.values()):
            slots = [index for index in range(local_id, len(counts), self.experts_per_rank) if counts[index]]
            if slots:
                batch = torch.cat([inputs[index] for index in slots], dim=0) if len(slots) > 1 else inputs[slots[0]]
                results = expert(batch).split([counts[index] for index in slots], dim=0)
                for index, result in zip(slots, results, strict=True):
                    outputs[index] = result
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def sum_replicated_gradients(self):
        """Sum partial gradients once after backward on globally normalized local losses."""
        replicas = [parameter for name, parameter in self.named_parameters()
                    if parameter_role(name) != "routed_experts" and parameter.requires_grad]
        if not replicas:
            return
        present = torch.tensor([parameter.grad is not None for parameter in replicas],
                               device=replicas[0].device, dtype=torch.int32)
        dist.all_reduce(present, op=dist.ReduceOp.SUM, group=self.group)
        for parameter, is_present in zip(replicas, present.tolist(), strict=True):
            if not is_present:
                continue
            grad = parameter.grad
            if grad is None:
                grad = torch.zeros_like(parameter)
            grad = grad.contiguous()
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=self.group)
            parameter.grad = grad
