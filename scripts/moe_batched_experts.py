"""Batched routed experts over a source-major EP receive buffer."""

import torch
from torch.nn import functional as F


def pack_expert_weights(experts):
    gate_up = torch.stack([
        torch.cat((expert.gate_proj.weight, expert.up_proj.weight), dim=0) for expert in experts
    ]).transpose(1, 2)
    down = torch.stack([expert.down_proj.weight for expert in experts]).transpose(1, 2)
    return gate_up, down


def compute_padded_experts(received, counts, expert_slots, capacity, weights):
    """Group rows by expert for batched GEMM, then restore their receive order."""
    num_rows, hidden_size = received.shape
    gate_up_weight, down_weight = weights
    flat_counts = counts.flatten()
    source_starts = (flat_counts.cumsum(0) - flat_counts).view_as(counts)
    expert_starts = counts.cumsum(0) - counts
    offsets = (expert_slots * capacity + expert_starts - source_starts).flatten()
    rows = offsets.repeat_interleave(flat_counts, output_size=num_rows)
    rows += torch.arange(num_rows, device=received.device)

    padded = received.new_zeros((gate_up_weight.size(0), capacity, hidden_size))
    padded.flatten(0, 1).index_copy_(0, rows, received)
    gate, up = torch.bmm(padded, gate_up_weight).chunk(2, dim=-1)
    output = torch.bmm(F.silu(gate) * up, down_weight)
    return output.flatten(0, 1).index_select(0, rows)
