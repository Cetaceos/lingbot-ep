"""Inference-only expert-parallel MoE with contiguous expert ownership."""

from collections.abc import Callable

import torch
import torch.distributed as dist

from scripts.moe.reference import MoeBlock, MoeConfig


EP_STAGE_MARKS = ("route", "pack", "counts", "dispatch", "experts", "combine", "reduce_shared", "end")


class ExpertParallelMoe(MoeBlock):
    """Replicate the router and shared expert, and shard the routed experts.

    Every rank in the group must call forward in the same order, including ranks
    whose local input has zero tokens. Routed expert state keys use global IDs.
    """

    def __init__(
        self,
        config: MoeConfig,
        group: dist.ProcessGroup | None = None,
        *,
        local_compute: str = "scan",
        expert_order: tuple[int, ...] | None = None,
    ):
        if not dist.is_initialized():
            raise RuntimeError("Initialize the process group before creating ExpertParallelMoe")
        if local_compute not in ("scan", "segments"):
            raise ValueError("local_compute must be scan or segments")
        rank = dist.get_rank(group)
        world_size = dist.get_world_size(group)
        if rank < 0:
            raise ValueError("The current rank must belong to the expert-parallel group")
        if config.num_experts % world_size:
            raise ValueError("num_experts must be divisible by the expert-parallel group size")

        experts_per_rank = config.num_experts // world_size
        first_expert = rank * experts_per_rank
        logical_ids = tuple(range(config.num_experts))
        order = logical_ids if expert_order is None else tuple(expert_order)
        if tuple(sorted(order)) != logical_ids:
            raise ValueError("expert_order must be a permutation of the logical expert IDs")
        super().__init__(config, order[first_expert:first_expert + experts_per_rank])
        # Nonpersistent placement leaves logical parameter keys and checkpoints intact.
        positions = None if expert_order is None else torch.tensor(order).argsort()
        self.register_buffer("expert_positions", positions, persistent=False)
        self.group = group
        self.world_size = world_size
        self.experts_per_rank = experts_per_rank
        self.local_compute = local_compute

    def dispatch_expert_ids(self, logical_ids: torch.Tensor) -> torch.Tensor:
        if self.expert_positions is None:
            return logical_ids
        return self.expert_positions.index_select(0, logical_ids)

    def _compute_local_experts(self, received: torch.Tensor, recv_counts: torch.Tensor) -> torch.Tensor:
        # A dispatch receive buffer is ordered by sender, then by local expert.
        rank_expert_ids = torch.arange(self.experts_per_rank, device=received.device).repeat(self.world_size)
        row_expert_ids = rank_expert_ids.repeat_interleave(recv_counts.flatten(), output_size=received.size(0))
        outputs = torch.empty_like(received)
        for local_id, expert in enumerate(self.experts.values()):
            rows = torch.where(row_expert_ids == local_id)[0]
            if rows.numel() == 0:
                continue
            expert_output = expert(received.index_select(0, rows)).to(outputs.dtype)
            outputs.index_copy_(0, rows, expert_output)
        return outputs

    def _compute_expert_segments(self, received: torch.Tensor, counts: list[int]) -> torch.Tensor:
        if received.size(0) == 0:
            return received

        # The counts already describe contiguous views in (source, expert) order.
        # Write into matching output views so Combine can reuse the dispatch order.
        inputs = received.split(counts, dim=0)
        outputs = torch.empty_like(received)
        output_views = outputs.split(counts, dim=0)
        for local_id, expert in enumerate(self.experts.values()):
            segments = [
                (inputs[index], output_views[index])
                for index in range(local_id, len(counts), self.experts_per_rank)
                if counts[index]
            ]
            if not segments:
                continue

            expert_inputs, destinations = zip(*segments)
            if len(segments) == 1:
                destinations[0].copy_(expert(expert_inputs[0]))
                continue

            batch = torch.cat(expert_inputs, dim=0)
            results = expert(batch).split([view.size(0) for view in destinations], dim=0)
            for destination, result in zip(destinations, results):
                destination.copy_(result)
        return outputs

    def _exchange(self, output, inputs, output_splits, input_splits):
        dist.all_to_all_single(output, inputs, output_splits, input_splits, group=self.group)
        return output

    def _sum_routed_rows(self, tokens, contributions, packed_rows, packed_routes):
        routed = tokens.new_zeros(tokens.shape, dtype=contributions.dtype)
        return routed.index_add_(0, packed_rows, contributions)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        mark_stage: Callable[[str], None] | None = None,
        compute_segments: Callable[[torch.Tensor, torch.Tensor, list[int]], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward(hidden_states, mark_stage=mark_stage, compute_segments=compute_segments)

    def _forward(
        self,
        hidden_states: torch.Tensor,
        *,
        mark_stage: Callable[[str], None] | None = None,
        compute_segments: Callable[[torch.Tensor, torch.Tensor, list[int]], torch.Tensor] | None = None,
        overlap_shared_with_counts: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mark_stage is not None:
            mark_stage("route")
        batch_size, sequence_length, hidden_size = hidden_states.shape
        tokens = hidden_states.reshape(batch_size * sequence_length, hidden_size)
        logits, chosen, weights = self.route(tokens)

        # Sorting by slot groups routes by destination rank, then by local expert.
        if mark_stage is not None:
            mark_stage("pack")
        expert_ids = self.dispatch_expert_ids(chosen.flatten())
        packed_routes = expert_ids.argsort(stable=True)
        packed_rows = packed_routes // self.config.top_k
        packed_tokens = tokens.index_select(0, packed_rows)
        send_counts = torch.bincount(expert_ids, minlength=self.config.num_experts)
        send_counts = send_counts.reshape(self.world_size, self.experts_per_rank)

        # Each destination gets one count for each of its experts from every sender.
        if mark_stage is not None:
            mark_stage("counts")
        recv_counts = torch.empty_like(send_counts)
        shared = None
        if overlap_shared_with_counts:
            counts_work = dist.all_to_all_single(recv_counts, send_counts, group=self.group, async_op=True)
            try:
                if mark_stage is not None:
                    mark_stage("shared_during_counts")
                shared = self.shared_output(tokens)
                if mark_stage is not None:
                    mark_stage("counts_wait")
            finally:
                counts_work.wait()
        else:
            dist.all_to_all_single(recv_counts, send_counts, group=self.group)
        counts_by_source = None
        if self.local_compute == "segments" or compute_segments is not None:
            # Include per-expert counts in the same device-to-host copy as the splits.
            metadata = torch.cat((send_counts.sum(1), recv_counts.flatten())).tolist()
            send_splits = metadata[:self.world_size]
            counts_by_source = metadata[self.world_size:]
            recv_splits = [
                sum(counts_by_source[start:start + self.experts_per_rank])
                for start in range(0, len(counts_by_source), self.experts_per_rank)
            ]
        else:
            send_splits, recv_splits = torch.stack((send_counts.sum(1), recv_counts.sum(1))).tolist()

        if mark_stage is not None:
            mark_stage("dispatch")
        received = self._exchange(tokens.new_empty((sum(recv_splits), hidden_size)),
                                  packed_tokens, recv_splits, send_splits)
        if mark_stage is not None:
            mark_stage("experts")
        if compute_segments is not None:
            computed = compute_segments(received, recv_counts, counts_by_source)
        elif counts_by_source is None:
            computed = self._compute_local_experts(received, recv_counts)
        else:
            computed = self._compute_expert_segments(received, counts_by_source)

        # Reversing the splits restores packed route order at the originating rank.
        if mark_stage is not None:
            mark_stage("combine")
        returned = self._exchange(torch.empty_like(packed_tokens), computed, send_splits, recv_splits)

        if mark_stage is not None:
            mark_stage("reduce_shared")
        accumulation_dtype = torch.promote_types(tokens.dtype, torch.float32)
        packed_weights = weights.flatten().index_select(0, packed_routes).to(accumulation_dtype)
        if packed_weights.requires_grad and not packed_weights.numel():
            # An empty source contributes no Router gradient, but still backpropagates through Combine.
            packed_weights = packed_weights.detach()
        contributions = returned.to(accumulation_dtype) * packed_weights.unsqueeze(1)
        routed = self._sum_routed_rows(tokens, contributions, packed_rows, packed_routes)
        if shared is None:
            shared = self.shared_output(tokens)
        output = (routed.to(tokens.dtype) + shared).reshape_as(hidden_states)
        if mark_stage is not None:
            mark_stage("end")
        return output, logits
