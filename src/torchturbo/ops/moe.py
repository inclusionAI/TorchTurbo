"""Shared MoE routing, transport and permutation contracts."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from torchturbo.runtime import DeviceRuntime


class VirtualExpertPlannerWorkspace:
    """Reusable peer-mapped histogram and local planner scratch for one EP group."""

    def __init__(
        self, *, num_experts: int, device: torch.device, group: dist.ProcessGroup | None,
        runtime: DeviceRuntime,
    ) -> None:
        self.runtime = runtime
        self.ep_group = group
        self.rank = dist.get_rank(group)
        ep_size = dist.get_world_size(group)
        self.scratch: dict[str, torch.Tensor] | None = None
        self.last_use: object | None = None
        # Evaluation may initialize a layer before its first training forward.
        with torch.inference_mode(False):
            window, self.histogram_handle = self.runtime.allocate_communication_buffer(
                ep_size * num_experts, dtype=torch.int64, device=device, group=group,
                peer_access=True,
            )
            self.gathered_counts = window.view(ep_size, num_experts)

    def destroy(self) -> None:
        """Drop the workspace's buffers while its process group is still alive."""
        if self.histogram_handle is not None or self.last_use is not None:
            self.runtime.synchronize()
        self.histogram_handle = self.gathered_counts = self.scratch = self.last_use = None


@dataclass(frozen=True, slots=True)
class HybridEPHandle:
    """Opaque dispatch state passed from ``hybrid_ep_dispatch`` to ``hybrid_ep_combine``."""

    row_indices: torch.Tensor
    expert_indices: torch.Tensor
    restore_shape: torch.Size
    ep_group: dist.ProcessGroup
    input_splits: list[int] | None
    output_splits: list[int] | None
    num_global_tokens_per_local_expert: torch.Tensor | None
    restore_output_by_local_experts: torch.Tensor | None


@dataclass(frozen=True, eq=False)
class MegaMoEContext:
    """Static expert execution settings; weights and routes are supplied per call."""

    ep_group: torch.distributed.ProcessGroup
    num_experts: int
    top_k: int
    swiglu_limit: float = 0.0
    clamp_after_silu: bool = False
    expert_balance: str | None = None
    max_tokens_per_rank: int | None = None


@dataclass(frozen=True, slots=True)
class MoEPermutation:
    """Data interface shared by ``moe_permutation`` and ``moe_unpermutation``.

    Packing creates one feature row per retained token/expert assignment,
    ordered by expert ID, then by source token ID. Unpermutation sums expert
    outputs in that row order back into their source tokens.

    All tensors are on the token device. The two index tensors describe the
    same assignments: slot order may differ between providers, but each
    ``row_indices[i, j]`` stays paired with ``expert_indices[i, j]``.
    """

    # Feature tensor of shape [num_packed_rows, hidden_size]. After permutation,
    # rows copy source token features with their original dtype and values;
    # routing weights have not been applied. Before unpermutation, supply expert
    # outputs in the same packed row order.
    tokens: torch.Tensor

    # Optional routing weights of shape [num_packed_rows], aligned with tokens
    # row by row and retaining the input probability dtype. None means no weights
    # were supplied for packing. Expert computation can use these weights;
    # unpermutation does not apply this field implicitly.
    probs: torch.Tensor | None

    # int32 tensor of shape [num_tokens, topk]. Entry [i, j] is the packed row for
    # source token i assigned to expert_indices[i, j]. Every packed row appears
    # exactly once. Assignments outside the retained prefix have indices
    # greater than or equal to num_packed_rows.
    row_indices: torch.Tensor

    # int64 tensor of shape [num_tokens, topk]. Entry [i, j] is the global expert
    # ID for the assignment at row_indices[i, j]. Unpermutation
    # uses these IDs to gather explicitly supplied dense merging weights. Output
    # slot order need not match the order of the expert IDs passed into permutation.
    expert_indices: torch.Tensor


def get_expert_indices(routing_map: torch.Tensor) -> torch.Tensor:
    """Derive fixed-top-k expert IDs when the caller has no cached selection."""
    num_tokens = routing_map.shape[0]
    if num_tokens == 0:
        return routing_map.new_empty((0, 0), dtype=torch.long)
    rows, experts = routing_map.nonzero(as_tuple=True)
    topk = experts.numel() // num_tokens
    expected_rows = (
        torch.arange(num_tokens, device=routing_map.device)
        .unsqueeze(1)
        .expand(num_tokens, topk)
        .reshape(-1)
    )
    if not torch.equal(rows, expected_rows):
        raise ValueError(
            "MoE permutation requires the same top-k count for every token."
        )
    return experts.view(num_tokens, topk)
