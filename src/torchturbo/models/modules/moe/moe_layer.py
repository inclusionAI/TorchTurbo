  # Adapted from NVIDIA Megatron-LM:
  # https://github.com/NVIDIA/Megatron-LM
  #
  # Copyright (c) 2019-2025, NVIDIA CORPORATION. All rights reserved.
  # Licensed under the BSD 3-Clause License.
  #
  # Modified by the TorchTurbo contributors.

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Union

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .moe_config import MoEConfig
from .router import TopKRouter
from .token_dispatcher import (
    MoEAlltoAllTokenDispatcher,
    MoEFlexTokenDispatcher,
    MoETokenDispatcher,
)
from .module import ModuleSpec, build_module


@dataclass
class MoESubmodules:
    """MoE Layer Submodule spec"""

    experts: Union[ModuleSpec, type] = None
    shared_experts: Union[ModuleSpec, type] = None


@dataclass
class MoERuntimeInputs:
    padding_mask: torch.Tensor | None = None
    # False while recomputation replays a forward that already counted its tokens.
    accumulate_tokens_per_expert: bool = True
    # Shared across decoder layers, indexed by absolute rollout column.
    replay_expert_ids: torch.Tensor | None = None
    replay_mode: str | None = None
    replay_validated: bool = False


class BaseMoELayer(torch.nn.Module, ABC):
    """Base class for a mixture of experts layer."""

    def __init__(
        self,
        config: MoEConfig,
        ep_group: dist.ProcessGroup,
        layer_number: Optional[int] = None,
        *,
        replay_layer_index: int | None = None,
    ) -> None:
        super().__init__()

        ep_size = dist.get_world_size(ep_group)
        ep_rank = dist.get_rank(ep_group)

        self.config = config
        self.expert_parallel_size = ep_size
        assert (
            self.expert_parallel_size > 0
        ), "Expected non-negative expert parallel size"

        assert self.config.num_moe_experts % self.expert_parallel_size == 0
        self.num_local_experts = (
            self.config.num_moe_experts // self.expert_parallel_size
        )
        local_expert_indices_offset = ep_rank * self.num_local_experts

        self.use_shared_expert = (
            self.config.moe_shared_expert_intermediate_size is not None
        )

        self.local_expert_indices = [
            local_expert_indices_offset + i for i in range(self.num_local_experts)
        ]
        assert all(
            map(lambda x: x < self.config.num_moe_experts, self.local_expert_indices)
        )
        self.router: TopKRouter = None
        self.experts = None
        self.shared_experts = None
        self.shared_expert = None
        self.shared_expert_gate = None
        self.token_dispatcher: Optional[MoETokenDispatcher] = None
        self.layer_number = layer_number
        self.replay_layer_index = replay_layer_index
        self._runtime_inputs = MoERuntimeInputs()

    def set_runtime_inputs(self, inputs: MoERuntimeInputs) -> None:
        self._runtime_inputs = inputs

    def _get_replay_inputs(self) -> tuple[torch.Tensor | None, str | None]:
        ids = self._runtime_inputs.replay_expert_ids
        if ids is None or self.replay_layer_index is None:
            return None, None
        return ids[:, self.replay_layer_index, :], self._runtime_inputs.replay_mode

    @abstractmethod
    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward method for the MoE layer."""
        pass


class MoELayer(BaseMoELayer):
    """
    Mixture of experts Layer **currently only supports no token dropping**.
    """

    def __init__(
        self,
        config: MoEConfig,
        ep_group: dist.ProcessGroup,
        submodules: Optional[MoESubmodules] = None,
        use_te: bool = False,
        layer_number: Optional[int] = None,
        sp_group: dist.ProcessGroup | None = None,
        *,
        replay_layer_index: int | None = None,
    ) -> None:
        self.use_te = use_te
        self.submodules = submodules
        super(MoELayer, self).__init__(
            config=config, ep_group=ep_group, layer_number=layer_number,
            replay_layer_index=replay_layer_index,
        )

        # Initialize router
        self.router = TopKRouter(
            config=self.config,
            layer_number=self.layer_number,
            sp_group=sp_group,
        )

        # Initialize token dispatcher
        if config.moe_token_dispatcher_type == "alltoall":
            self.token_dispatcher = MoEAlltoAllTokenDispatcher(
                self.num_local_experts,
                self.local_expert_indices,
                config=self.config,
                ep_group=ep_group,
            )
        elif config.moe_token_dispatcher_type == "flex":
            self.token_dispatcher = MoEFlexTokenDispatcher(
                self.num_local_experts,
                self.local_expert_indices,
                config=self.config,
                ep_group=ep_group,
            )
        else:
            raise ValueError(
                f"Unsupported token dispatcher type: {config.moe_token_dispatcher_type}"
            )

        # Initialize experts
        self.experts = build_module(
            self.submodules.experts,
            self.num_local_experts,
            self.use_te,
            self.config,
            layer_number=self.layer_number,
        )
        if config.moe_virtual_expert_load_balance:
            self.token_dispatcher._comm_manager.bind_experts(self.experts)

        # Initialize shared experts
        if self.use_shared_expert:
            self.shared_experts = build_module(
                self.submodules.shared_experts, config=self.config
            )

    def _forward_shared_experts(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Compute optional shared-expert outputs on the original hidden layout."""
        output = None
        if self.shared_expert is not None:
            output = self.shared_expert(hidden_states)
            output = F.sigmoid(self.shared_expert_gate(hidden_states)) * output
        if self.shared_experts is not None:
            shared_output = self.shared_experts(hidden_states)
            output = shared_output if output is None else output + shared_output
        return output

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route tokens, compute local experts, and combine their outputs."""
        dispatcher = self.token_dispatcher
        try:
            hidden_states = dispatcher.wrap_layer_input(hidden_states)
            replay_ids, replay_mode = self._get_replay_inputs()
            probs, routing_map, expert_indices, logits = self.router(
                hidden_states, input_ids, self._runtime_inputs.padding_mask,
                self._runtime_inputs.accumulate_tokens_per_expert,
                replay_expert_ids=replay_ids,
                replay_mode=replay_mode,
                replay_validated=self._runtime_inputs.replay_validated,
            )
            logits = logits.view(-1, logits.shape[-1])
            # Reuse stage variables so completed layouts are not kept alive here.
            if self.config.moe_token_dispatcher_type == "flex":
                expert_tokens, expert_probs = dispatcher.dispatch_preprocess(
                    hidden_states, routing_map, probs,
                    padding_mask=self._runtime_inputs.padding_mask,
                )
            else:
                expert_tokens, expert_probs = dispatcher.dispatch_preprocess(
                    hidden_states, routing_map, probs, expert_indices=expert_indices,
                )
            del routing_map, probs, expert_indices
            shared_expert_output = (
                self._forward_shared_experts(hidden_states)
                if self.config.moe_virtual_expert_load_balance
                else None
            )
            expert_tokens, expert_probs = dispatcher.token_dispatch(expert_tokens, expert_probs)
            expert_tokens, tokens_per_expert, expert_probs = dispatcher.dispatch_postprocess(
                expert_tokens, expert_probs,
            )
            expert_tokens, bias = self.experts(
                expert_tokens, tokens_per_expert, expert_probs,
            )
            del expert_probs
            assert bias is None, "Bias is not supported in MoE token dispatch"
            expert_tokens = dispatcher.combine_preprocess(expert_tokens)
            expert_tokens = dispatcher.token_combine(expert_tokens)
            expert_tokens = dispatcher.combine_postprocess(expert_tokens)
            output = expert_tokens.to(hidden_states.dtype)

            if not self.config.moe_virtual_expert_load_balance:
                shared_expert_output = self._forward_shared_experts(hidden_states)
            if shared_expert_output is not None:
                output = output + shared_expert_output
            output = dispatcher.finalize_layer_output(output)
            return output, logits
        finally:
            dispatcher.release_routing_state()
