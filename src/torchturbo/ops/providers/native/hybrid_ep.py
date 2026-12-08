"""Native fallback for HybridEP token dispatch and combine."""

from __future__ import annotations

import torch
import torch.distributed as dist

from torchturbo.models.modules.comm import all_to_all

from ...base import OpImpl, OpImplKind
from ...moe import HybridEPHandle, MoEPermutation
from ...registry import register_op
from .moe_permutation import TorchMoEMaskPermutation, TorchMoEMaskUnpermutation, TorchMoESortChunks


@register_op(
    op_name="hybrid_ep_dispatch",
    impl_name="torch_hybrid_ep_dispatch",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchHybridEPDispatch(OpImpl):
    _permute = TorchMoEMaskPermutation()
    _sort_chunks = TorchMoESortChunks()
    _chunk_metadata_on_device = False

    def __call__(
        self,
        hidden_states: torch.Tensor,
        routing_map: torch.Tensor | None,
        probs: torch.Tensor,
        ep_group: dist.ProcessGroup,
        num_local_experts: int,
        router_topk: int,
        expert_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, HybridEPHandle]:
        """Permute tokens, exchange across EP, and sort by local expert."""
        ep_size = dist.get_world_size(ep_group)
        num_experts = ep_size * num_local_experts
        num_tokens = hidden_states.shape[0]
        if routing_map is not None and routing_map.dtype == torch.bool:
            if routing_map.shape != (num_tokens, num_experts):
                raise ValueError("Routing mask must have shape [num_tokens, num_experts].")
            if expert_indices is None:
                selected, expert_indices = routing_map.to(probs.dtype).topk(router_topk, dim=-1)
                expert_indices = expert_indices.masked_fill(selected == 0, -1)
        elif routing_map is not None:
            expert_indices = routing_map

        if expert_indices is None or expert_indices.shape != (num_tokens, router_topk):
            raise ValueError("Expert indices must have shape [num_tokens, router_topk].")
        expert_indices = expert_indices.long()
        if routing_map is None or routing_map.dtype == torch.bool:
            if probs.shape != (num_tokens, num_experts):
                raise ValueError("Dense probabilities must have shape [num_tokens, num_experts].")
            probs = probs.gather(1, expert_indices.clamp_min(0))
        elif probs.shape != expert_indices.shape:
            raise ValueError("Compact route IDs and probabilities must have the same shape.")

        # Bucket zero counts padding (-1). Only real experts enter EP splits.
        ids = expert_indices.flatten()
        counts = ids.new_zeros(num_experts + 1)
        counts.scatter_add_(0, ids + 1, torch.ones_like(ids))
        num_local_tokens_per_expert = counts[1:]
        if ep_size > 1:
            ep_rank = dist.get_rank(ep_group)
            global_tokens_per_expert = torch.empty(
                ep_size * num_experts,
                dtype=num_local_tokens_per_expert.dtype,
                device=num_local_tokens_per_expert.device,
            )
            dist.all_gather_into_tensor(
                global_tokens_per_expert, num_local_tokens_per_expert, group=ep_group,
            )
            global_tokens_per_expert = global_tokens_per_expert.reshape(
                ep_size, num_experts,
            )
            local_start = ep_rank * num_local_experts
            num_global_tokens_per_local_expert = global_tokens_per_expert[
                :, local_start : local_start + num_local_experts
            ].contiguous()
            input_splits_tensor = (
                num_local_tokens_per_expert.reshape(ep_size, num_local_experts).sum(dim=1)
            )
            # Transfer send and receive counts together for the host split lists.
            host_metadata = torch.cat((
                input_splits_tensor,
                num_global_tokens_per_local_expert.flatten(),
            )).to("cpu")
            input_splits = host_metadata[:ep_size].tolist()
            received_counts = host_metadata[ep_size:].view(ep_size, num_local_experts)
            output_splits = received_counts.sum(dim=1).tolist()
            tokens_per_expert = received_counts.sum(dim=0)
            num_valid = sum(input_splits)
            if not self._chunk_metadata_on_device:
                num_global_tokens_per_local_expert = received_counts
        else:
            num_global_tokens_per_local_expert = num_local_tokens_per_expert.unsqueeze(0)
            tokens_per_expert = num_local_tokens_per_expert.to("cpu")
            input_splits = None
            output_splits = None
            num_valid = int(tokens_per_expert.sum())

        permute = self._permute
        if num_valid != expert_indices.numel():
            # A sentinel after the last real expert keeps padded slots out of EP.
            expert_indices = expert_indices.masked_fill(expert_indices == -1, num_experts)
            # Fixed-top-k kernels require one packed row per inverse index.
            permute = TorchHybridEPDispatch._permute
        permutation = permute(
            hidden_states, expert_indices=expert_indices, probs=probs, num_out_tokens=num_valid,
        )
        dispatched_hidden = all_to_all(
            ep_group, permutation.tokens, output_splits, input_splits,
        )
        dispatched_probs = all_to_all(
            ep_group, permutation.probs, output_splits, input_splits,
        )
        restore_output_by_local_experts = None
        if ep_size > 1 and num_local_experts > 1:
            chunk_indices = torch.arange(
                ep_size * num_local_experts, device=num_global_tokens_per_local_expert.device,
            ).reshape(ep_size, num_local_experts)
            sort_input_by_local_experts = chunk_indices.T.ravel()
            restore_output_by_local_experts = chunk_indices.reshape(
                num_local_experts, ep_size,
            ).T.ravel()
            dispatched_hidden, dispatched_probs = self._sort_chunks(
                dispatched_hidden,
                num_global_tokens_per_local_expert.ravel(),
                sort_input_by_local_experts,
                probs=dispatched_probs,
            )

        handle = HybridEPHandle(
            row_indices=permutation.row_indices,
            expert_indices=permutation.expert_indices,
            restore_shape=hidden_states.shape,
            ep_group=ep_group,
            input_splits=input_splits,
            output_splits=output_splits,
            num_global_tokens_per_local_expert=(
                num_global_tokens_per_local_expert
                if ep_size > 1 and num_local_experts > 1
                else None
            ),
            restore_output_by_local_experts=restore_output_by_local_experts,
        )
        return dispatched_hidden, dispatched_probs, tokens_per_expert, handle


@register_op(
    op_name="hybrid_ep_combine",
    impl_name="torch_hybrid_ep_combine",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchHybridEPCombine(OpImpl):
    _unpermute = TorchMoEMaskUnpermutation()
    _sort_chunks = TorchMoESortChunks()

    def __call__(
        self,
        hidden_states: torch.Tensor,
        handle: HybridEPHandle,
    ) -> torch.Tensor:
        """Restore chunk order, return across EP, and unpermute to source rows."""
        if handle.restore_output_by_local_experts is not None:
            hidden_states, _ = self._sort_chunks(
                hidden_states,
                handle.num_global_tokens_per_local_expert.T.ravel(),
                handle.restore_output_by_local_experts,
            )
        combined = all_to_all(
            handle.ep_group,
            hidden_states,
            handle.input_splits,
            handle.output_splits,
        )
        permutation = MoEPermutation(combined, None, handle.row_indices, handle.expert_indices)
        unpermute = self._unpermute
        if combined.shape[0] != handle.expert_indices.numel():
            unpermute = TorchHybridEPCombine._unpermute
        return unpermute(permutation, handle.restore_shape)
