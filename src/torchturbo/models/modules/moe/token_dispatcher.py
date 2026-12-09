# Adapted from NVIDIA Megatron-LM:
# https://github.com/NVIDIA/Megatron-LM
#
# Copyright (c) 2019-2025, NVIDIA CORPORATION. All rights reserved.
# Licensed under the BSD 3-Clause License.
#
# Modified by the TorchTurbo contributors.

from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.distributed as dist

from torchturbo.ops import ops
from torchturbo.ops.moe import HybridEPHandle, MoEPermutation, get_expert_indices
from torchturbo.runtime import TurboDevice, get_device_runtime

from ..comm.comm import all_to_all, gather_from_sequence_parallel_region
from .moe_config import MoEConfig
from .utils import maybe_move_tensor_to_cpu
from .virtual_expert_load_balancer import VirtualExpertLoadBalancer


class MoETokenDispatcher(ABC):
    """Separate source layout, EP communication, and local expert layout."""

    def __init__(self, config: MoEConfig, ep_group: dist.ProcessGroup) -> None:
        self.config = config
        self.ep_size = config.expert_model_parallel_size or 1
        self.ep_group = ep_group

    def wrap_layer_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the layer input unchanged."""
        return hidden_states

    def finalize_layer_output(self, output: torch.Tensor) -> torch.Tensor:
        """Return the layer output unchanged."""
        return output

    def release_routing_state(self) -> None:
        """Release per-forward routing tensors after combine or recompute early exit."""

    @abstractmethod
    def dispatch_preprocess(
        self,
        hidden_states: torch.Tensor,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Group source tokens by destination expert and prepare counts."""
        raise NotImplementedError

    @abstractmethod
    def token_dispatch(
        self, hidden_states: torch.Tensor, probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Send source tokens to their expert ranks."""
        raise NotImplementedError

    @abstractmethod
    def dispatch_postprocess(
        self, hidden_states: torch.Tensor, probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Group received tokens by local expert."""
        raise NotImplementedError

    @abstractmethod
    def combine_preprocess(
        self, hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Restore local expert outputs to the received chunk order."""
        raise NotImplementedError

    @abstractmethod
    def token_combine(
        self, hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Return expert outputs to their source ranks."""
        raise NotImplementedError

    @abstractmethod
    def combine_postprocess(
        self, hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Sum expert contributions and restore the source-token shape."""
        raise NotImplementedError


class MoEAlltoAllTokenDispatcher(MoETokenDispatcher):
    """Variable-size all-to-all dispatch without token dropping or TP."""

    def __init__(
        self, num_local_experts: int, local_expert_indices: list[int],
        config: MoEConfig, ep_group: dist.ProcessGroup,
    ) -> None:
        super().__init__(config=config, ep_group=ep_group)
        self.num_local_experts = num_local_experts
        assert config.num_moe_experts is not None
        self.num_experts = config.num_moe_experts
        assert self.num_local_experts > 0, "Expected at least one expert"
        self.local_expert_indices = local_expert_indices
        assert len(local_expert_indices) == num_local_experts, "Invalid local expert indices"
        for i in range(len(local_expert_indices) - 1):
            assert local_expert_indices[i] == local_expert_indices[i + 1] - 1, (
                "local_expert_indices must be continuous"
            )

        self.requires_expert_splits = False
        self.global_counts: torch.Tensor | None = None
        self.global_expert_splits: np.ndarray | None = None
        self.device_runtime = get_device_runtime()
        self._keep_expert_counts_on_device = self.device_runtime.turbo_device == TurboDevice.NPU
        index_device = self.device_runtime.device
        input_chunk_idxs = torch.arange(self.num_experts, device=index_device)
        self.sort_input_by_local_experts = input_chunk_idxs.reshape(
            -1, self.num_local_experts
        ).T.ravel()
        self.restore_output_by_local_experts = input_chunk_idxs.reshape(
            self.num_local_experts, -1
        ).T.ravel()

        # Start DtoH before source permutation, then wait at the first host user.
        if self.ep_size > 1:
            self.sync_point = "before_ep_alltoall"
        elif self._keep_expert_counts_on_device:
            self.sync_point = None
        else:
            self.sync_point = "before_finish"
        self.dtoh_stream = self.device_runtime.new_stream() if self.sync_point is not None else None

        self.hidden_shape: torch.Size | None = None
        self.hidden_shape_before_permute: torch.Size | None = None
        self.permutation_row_indices: torch.Tensor | None = None
        self.permutation_expert_indices: torch.Tensor | None = None
        self.tokens_per_expert: torch.Tensor | None = None
        self.num_global_tokens_per_local_expert: torch.Tensor | None = None
        self.input_splits: torch.Tensor | np.ndarray | None = None
        self.output_splits: torch.Tensor | np.ndarray | None = None

    def preprocess(
        self, routing_map: torch.Tensor | None = None, *, expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute device counts and split sizes without copying them to CPU."""
        # Source counts are ordered by destination rank, then expert.
        assignments = expert_indices if expert_indices is not None else routing_map
        if assignments is None:
            raise ValueError("Alltoall preprocessing requires a routing map or expert indices.")
        if assignments.dtype == torch.bool:
            local_counts = assignments.sum(dim=0)
        else:
            indices = assignments.flatten().long()
            local_counts = indices.new_zeros(self.num_experts).scatter_add_(
                0, indices, torch.ones_like(indices),
            )
        self.global_expert_splits = None
        self.input_splits = None
        self.output_splits = None
        if self.ep_size > 1:
            self.input_splits = local_counts.reshape(
                self.ep_size, self.num_local_experts
            ).sum(axis=1)
            global_counts = gather_from_sequence_parallel_region(
                local_counts, group=self.ep_group
            ).reshape(self.ep_size, self.num_experts)
            self.global_counts = global_counts
            received_counts = global_counts[
                :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
            ].contiguous()
            self.output_splits = received_counts.sum(axis=1)
            tokens_per_expert = received_counts.sum(dim=0)
        else:
            received_counts = local_counts.reshape(1, self.num_local_experts)
            self.global_counts = received_counts
            tokens_per_expert = local_counts
        self.num_global_tokens_per_local_expert = received_counts
        return tokens_per_expert

    def dispatch_preprocess(
        self,
        hidden_states: torch.Tensor,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        *,
        expert_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Group source tokens and probabilities for weighting inside the experts."""
        if expert_indices is None:
            expert_indices = get_expert_indices(routing_map).view(
                routing_map.shape[0], self.config.moe_router_topk,
            )
        self.hidden_shape = hidden_states.shape
        self.tokens_per_expert = self.preprocess(expert_indices)
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        self.hidden_shape_before_permute = hidden_states.shape
        self._maybe_dtoh_and_synchronize("before_permutation_1")
        permutation = ops.moe_permutation(
            hidden_states, routing_map, probs=probs, expert_indices=expert_indices,
        )
        # Combine needs only the permutation indices after expert communication.
        self.permutation_row_indices = permutation.row_indices
        self.permutation_expert_indices = permutation.expert_indices
        self._maybe_dtoh_and_synchronize("before_ep_alltoall")
        return permutation.tokens, permutation.probs

    def token_dispatch(
        self, hidden_states: torch.Tensor, probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exchange expert inputs and routing probabilities."""
        hidden_states = all_to_all(
            self.ep_group, hidden_states, self.output_splits, self.input_splits,
        )
        probs = all_to_all(
            self.ep_group, probs, self.output_splits, self.input_splits,
        )
        return hidden_states, probs

    def dispatch_postprocess(
        self, hidden_states: torch.Tensor, probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Transpose received chunks from source-rank order to expert order."""
        if self.num_local_experts > 1:
            hidden_states, probs = ops.moe_sort_chunks(
                hidden_states, self.num_global_tokens_per_local_expert.ravel(),
                self.sort_input_by_local_experts,
                probs=probs,
            )
        self._maybe_dtoh_and_synchronize("before_finish")
        return hidden_states, self.tokens_per_expert, probs

    def combine_preprocess(
        self, hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Transpose expert outputs back to source-rank chunk order."""
        if self.num_local_experts > 1:
            hidden_states, _ = ops.moe_sort_chunks(
                hidden_states, self.num_global_tokens_per_local_expert.T.ravel(),
                self.restore_output_by_local_experts,
            )
        return hidden_states

    def token_combine(
        self, hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Return chunks with the inverse of the dispatch split sizes."""
        return all_to_all(
            self.ep_group, hidden_states, self.input_splits, self.output_splits,
        )

    def combine_postprocess(
        self, hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Sum already weighted expert outputs and restore source-token order."""
        permutation = MoEPermutation(
            hidden_states, None, self.permutation_row_indices, self.permutation_expert_indices,
        )
        output = ops.moe_unpermutation(
            permutation, restore_shape=self.hidden_shape_before_permute,
        )
        output = output.view(self.hidden_shape)
        self.release_routing_state()
        return output

    def release_routing_state(self) -> None:
        self.permutation_row_indices = self.permutation_expert_indices = None
        self.num_global_tokens_per_local_expert = None

    def _maybe_dtoh_and_synchronize(self, point: str) -> None:
        if self.sync_point is None:
            return
        if point == "before_permutation_1":
            current_stream = self.device_runtime.current_stream()
            on_side_stream = (
                current_stream is not None
                and self.dtoh_stream is not None
                and current_stream != self.dtoh_stream
            )
            if on_side_stream:
                self.dtoh_stream.wait_stream(current_stream)
            with self.device_runtime.stream(self.dtoh_stream):
                if self.requires_expert_splits:
                    self.global_expert_splits = maybe_move_tensor_to_cpu(
                        self.global_counts, as_numpy=True, record_stream=on_side_stream,
                    )
                if not self._keep_expert_counts_on_device:
                    self.tokens_per_expert = maybe_move_tensor_to_cpu(
                        self.tokens_per_expert, record_stream=on_side_stream,
                    )
                self.input_splits = maybe_move_tensor_to_cpu(
                    self.input_splits, as_numpy=True, record_stream=on_side_stream,
                )
                self.output_splits = maybe_move_tensor_to_cpu(
                    self.output_splits, as_numpy=True, record_stream=on_side_stream,
                )
        if point == self.sync_point:
            self.device_runtime.synchronize_stream(self.dtoh_stream)


class _DispatchManager(ABC):
    """A manager class to handle dispatch and combine processes for MoEFlexTokenDispatcher."""

    @abstractmethod
    def setup_metadata(
        self,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> None:
        """Set up metadata of routing_map and probs."""
        raise NotImplementedError

    @abstractmethod
    def dispatch(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Permute hidden_states and dispatch according to the routing metadata."""
        raise NotImplementedError

    @abstractmethod
    def get_permuted_hidden_states_by_experts(
        self, hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the permuted hidden states and probabilities by local experts."""
        raise NotImplementedError

    @abstractmethod
    def get_restored_hidden_states_by_experts(
        self, hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Restore the hidden states by local experts."""
        raise NotImplementedError

    @abstractmethod
    def combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Combine and unpermute the hidden states after expert processing."""
        raise NotImplementedError

    def wrap_layer_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the layer input unchanged."""
        return hidden_states

    def finalize_layer_output(self, output: torch.Tensor) -> torch.Tensor:
        """Return the layer output unchanged."""
        return output

    def release_routing_state(self) -> None:
        """Release per-forward routing tensors after combine or recompute early exit."""


class _HybridEPManager(_DispatchManager):
    """Manager class for token distribution using HybridEP backend."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_local_experts: int,
        num_experts: int,
        config: MoEConfig,
        router_topk: int | None = None,
    ) -> None:
        self.group = group
        self.num_local_experts = num_local_experts
        self.num_experts = num_experts
        self.router_topk = router_topk if router_topk is not None else config.moe_router_topk
        self.config = config

        self.routing_map: torch.Tensor | None = None
        self.topk_idx: torch.Tensor | None = None
        self.token_probs: torch.Tensor | None = None
        self.dispatched_probs: torch.Tensor | None = None
        self.tokens_per_expert: torch.Tensor | None = None
        self.handle: HybridEPHandle | None = None

    def setup_metadata(
        self,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> None:
        num_tokens = routing_map.shape[0]
        probs = probs.reshape(num_tokens, self.num_experts)
        if padding_mask is not None:
            padding_rows = padding_mask.reshape(-1).bool()
            assert padding_rows.shape[0] == num_tokens, (
                f"padding_mask has {padding_rows.shape[0]} tokens, routing_map has {num_tokens}"
            )
            probs = probs.masked_fill(padding_rows.unsqueeze(-1), 0)
            if routing_map.dtype == torch.bool:
                routing_map = routing_map.reshape(num_tokens, self.num_experts) & (
                    ~padding_rows
                ).unsqueeze(-1)
            else:
                routing_map = routing_map.reshape(num_tokens, self.router_topk).masked_fill(
                    padding_rows.unsqueeze(-1), -1
                )

        if routing_map.dtype == torch.bool:
            self.routing_map = routing_map.reshape(num_tokens, self.num_experts)
            self.topk_idx = None
        else:
            self.routing_map = None
            self.topk_idx = routing_map.reshape(num_tokens, self.router_topk).contiguous()
        self.token_probs = probs

    def dispatch(
        self, hidden_states: torch.Tensor, async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ) -> torch.Tensor:
        if self.token_probs.dtype != torch.float32:
            self.token_probs = self.token_probs.float()
        dispatched_hidden, self.dispatched_probs, self.tokens_per_expert, self.handle = (
            ops.hybrid_ep_dispatch(
                hidden_states, self.routing_map, self.token_probs, self.group,
                self.num_local_experts, self.router_topk, expert_indices=self.topk_idx,
            )
        )
        return dispatched_hidden

    def combine(
        self, hidden_states: torch.Tensor, async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ) -> torch.Tensor:
        hidden_states = ops.hybrid_ep_combine(hidden_states, self.handle)
        self.dispatched_probs = self.tokens_per_expert = self.handle = None
        return hidden_states

    def release_routing_state(self) -> None:
        self.routing_map = self.topk_idx = self.token_probs = None
        self.dispatched_probs = self.tokens_per_expert = self.handle = None

    def get_permuted_hidden_states_by_experts(
        self, hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return hidden_states, self.dispatched_probs

    def get_restored_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    def get_number_of_tokens_per_expert(self) -> torch.Tensor:
        return self.tokens_per_expert


class _VirtualExpertHybridEPManager(VirtualExpertLoadBalancer, _HybridEPManager):
    """Glue virtual-expert load balancing onto the HybridEP transport."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_local_experts: int,
        num_experts: int,
        config: MoEConfig,
        router_topk: int | None = None,
    ) -> None:
        router_topk = router_topk if router_topk is not None else config.moe_router_topk
        self.initialize_virtual_expert_load_balancer(
            group=group,
            num_local_experts=num_local_experts,
            router_topk=router_topk,
            num_experts=num_experts,
            config=config,
        )
        # HybridEP transports to the runtime experts: the natives plus the virtual-expert slots.
        super().__init__(
            group=group,
            num_local_experts=self.num_runtime_experts,
            num_experts=self.ep_size * self.num_runtime_experts,
            config=config,
            router_topk=router_topk,
        )

    def setup_metadata(
        self,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> None:
        """Consume compact router metadata and start the planner and weight push."""
        if (
            routing_map.dtype not in (torch.int16, torch.int32, torch.int64)
            or routing_map.ndim != 2
            or routing_map.shape[1] != self.router_topk
            or probs.shape != routing_map.shape
        ):
            raise ValueError("MoonEP requires expert IDs and probabilities shaped [tokens, topk].")
        top_indices = routing_map.long()
        if padding_mask is not None:
            if padding_mask.numel() != routing_map.shape[0]:
                raise ValueError("MoonEP padding_mask must contain one entry per token.")
            probs = probs.masked_fill(padding_mask.reshape(-1, 1).bool(), 0)
        self.token_probs = probs
        self.plan_dispatch(top_indices)

    def dispatch(
        self, hidden_states: torch.Tensor, async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ) -> torch.Tensor:
        hidden_states, runtime_experts = self.prepare_virtual_expert_dispatch(hidden_states)
        # HybridEP's metadata from the planner's runtime ids and the router's probabilities.
        # Upstream HybridEP accepts expert IDs with full-width probabilities.
        runtime_probs = self.token_probs.new_zeros(
            (runtime_experts.shape[0], self.num_experts)
        ).scatter(1, runtime_experts.long(), self.token_probs)
        super().setup_metadata(runtime_experts, runtime_probs)

        return super().dispatch(
            hidden_states,
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )

    def combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ) -> torch.Tensor:
        hidden_states = self.prepare_virtual_expert_combine(hidden_states)
        hidden_states = super().combine(
            hidden_states,
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        self.token_probs = self.routing_map = self.topk_idx = None
        return hidden_states


class MoEFlexTokenDispatcher(MoETokenDispatcher):
    """Flexible token dispatcher delegating communication to _DispatchManager."""

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: list[int],
        config: MoEConfig,
        ep_group: dist.ProcessGroup,
    ) -> None:
        super().__init__(config=config, ep_group=ep_group)
        assert config.num_moe_experts is not None
        self.num_local_experts = num_local_experts
        self.local_expert_indices = local_expert_indices
        self.hidden_shape: torch.Size | None = None
        manager_cls = (
            _VirtualExpertHybridEPManager
            if self.config.moe_virtual_expert_load_balance
            else _HybridEPManager
        )
        self._comm_manager: _DispatchManager = manager_cls(
            group=ep_group,
            num_local_experts=num_local_experts,
            num_experts=config.num_moe_experts,
            config=config,
        )

    def wrap_layer_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Wrap the layer input through the communication manager."""
        return self._comm_manager.wrap_layer_input(hidden_states)

    def finalize_layer_output(self, output: torch.Tensor) -> torch.Tensor:
        """Finalize the layer output through the communication manager."""
        return self._comm_manager.finalize_layer_output(output)

    def release_routing_state(self) -> None:
        self._comm_manager.release_routing_state()

    def dispatch_preprocess(
        self,
        hidden_states: torch.Tensor,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.hidden_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        self._comm_manager.setup_metadata(routing_map, probs, padding_mask=padding_mask)
        return hidden_states, self._comm_manager.token_probs

    def token_dispatch(
        self, hidden_states: torch.Tensor, probs: torch.Tensor | None = None,
        async_finish: bool = True, allocate_on_comm_stream: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dispatched_hidden_states = self._comm_manager.dispatch(
            hidden_states, async_finish, allocate_on_comm_stream,
        )
        return dispatched_hidden_states, self._comm_manager.dispatched_probs

    def dispatch_postprocess(
        self, hidden_states: torch.Tensor, probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global_input_tokens, permuted_probs = (
            self._comm_manager.get_permuted_hidden_states_by_experts(hidden_states)
        )
        tokens_per_expert = self._comm_manager.get_number_of_tokens_per_expert()
        return global_input_tokens, tokens_per_expert, permuted_probs

    def combine_preprocess(
        self, hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self._comm_manager.get_restored_hidden_states_by_experts(hidden_states)

    def token_combine(
        self, hidden_states: torch.Tensor, async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ) -> torch.Tensor:
        return self._comm_manager.combine(hidden_states, async_finish, allocate_on_comm_stream)

    def combine_postprocess(
        self, hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return hidden_states.view(self.hidden_shape)
