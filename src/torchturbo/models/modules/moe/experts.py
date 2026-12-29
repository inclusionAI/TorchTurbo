  # Adapted from NVIDIA Megatron-LM:
  # https://github.com/NVIDIA/Megatron-LM
  #
  # Copyright (c) 2019-2025, NVIDIA CORPORATION. All rights reserved.
  # Licensed under the BSD 3-Clause License.
  #
  # Modified by the TorchTurbo contributors.

import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from .grouped_linear import grouped_linear
from .moe_config import MoEConfig
from torchturbo.ops import ops
from torchturbo.ops.moe import MegaMoEContext
from torchturbo.logging import get_logger

if TYPE_CHECKING:
    from torchturbo.engine.optimizers import MuonParameterSpec
    from .virtual_expert_load_balancer import VirtualExpertLoadBalancer

logger = get_logger(__name__)

try:
    from transformer_engine.pytorch import GroupedLinear
except ImportError:
    GroupedLinear = None


def transformer_engine_is_available():
    """Check if transformer_engine is available."""
    return GroupedLinear is not None


class NativeGroupedLinear(torch.nn.Module):
    """Grouped linear projection with one packed parameter for its experts."""

    def __init__(self, num_experts: int, in_features: int, out_features: int, dtype: torch.dtype):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.empty(num_experts * in_features, out_features, dtype=dtype))

    def forward(
        self, hidden: torch.Tensor, counts: torch.Tensor, *,
        weight: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
        wgrad_counts: torch.Tensor | None = None,
        wgrad_store: Callable[[torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        if weight is None:
            weight = self.weight.view(-1, self.in_features, self.out_features)
        return grouped_linear(
            hidden, counts, weight=weight,
            wgrad_store=wgrad_store if self.weight.requires_grad else None,
            wgrad_counts=wgrad_counts,
        )


class GroupedMLP(torch.nn.Module):
    """An efficient implementation of the Experts layer using GroupedGEMM.

    Executes multiple experts in parallel to maximize computational efficiency.
    """

    def __init__(
        self,
        num_local_experts: int,
        use_te: bool,
        config: MoEConfig,
        layer_number: int = None,
    ):
        super().__init__()
        if config.moe_virtual_expert_load_balance and use_te:
            raise ValueError(
                "Virtual-expert load balancing does not support TE experts; "
                "use fused-weight GroupedMLP."
            )
        self.config = config
        self._load_balancer: VirtualExpertLoadBalancer | None = None
        self.num_local_experts = num_local_experts
        self.layer_number = layer_number
        limit_list = getattr(config, "moe_swiglu_limit", None)
        if (
            limit_list is not None
            and layer_number is not None
            and 0 <= layer_number < len(limit_list)
        ):
            self.swiglu_limit = float(limit_list[layer_number])
        else:
            self.swiglu_limit = 0.0

        if self.swiglu_limit < 0:
            raise ValueError("moe_swiglu_limit must be non-negative.")

        if self.config.gated_linear_unit:
            if self.config.activation_func not in (F.silu, F.gelu):
                raise ValueError(
                    "Activation function must be silu or gelu when using GroupedMLP."
                )

            def glu(x):
                if (
                    self.config.activation_func is F.silu
                    and self.swiglu_limit == 0.0
                ):
                    return ops.swiglu(x)
                return ops.gated_activation(
                    x,
                    activation_func=self.config.activation_func,
                    limit=self.swiglu_limit,
                    clamp_gate_after_activation=(
                        self.config.moe_swiglu_clamp_gate_after_activation
                    ),
                )

            self.activation_func = glu
        else:
            self.activation_func = self.config.activation_func

        # How many feature each rank holds for fc1 and fc2, respectively.
        if config.gated_linear_unit:
            fc1_output_size = self.config.moe_ffn_hidden_size * 2
        else:
            fc1_output_size = self.config.moe_ffn_hidden_size
        fc1_output_size_per_partition = fc1_output_size

        fc2_input_size = self.config.moe_ffn_hidden_size * self.num_local_experts
        fc2_input_size_per_partition = fc2_input_size

        # Note: The current kernel implementations of grouped_gemm
        # does not support transposition with CUTLASS grouped GEMM
        # (https://github.com/fanshiqing/grouped_gemm/blob/main/csrc/grouped_gemm.cu#L355-L358)
        # and as a result we avoid allocate the transpose of weights.
        # Initialize weight.
        self.use_te = use_te
        if transformer_engine_is_available() and self.use_te:
            logger.debug_rank0("Using TE GroupedLinear.")
            self.fc1_linear = GroupedLinear(
                num_gemms=self.num_local_experts,
                in_features=self.config.hidden_size,
                out_features=fc1_output_size_per_partition,
                bias=False,  # bias not supported in original implementation
                params_dtype=config.params_dtype,
                device="cuda",
            )

            self.fc2_linear = GroupedLinear(
                num_gemms=self.num_local_experts,
                in_features=fc2_input_size_per_partition // self.num_local_experts,
                out_features=self.config.hidden_size,
                bias=False,  # bias not supported in original implementation
                params_dtype=config.params_dtype,
                device="cuda",
            )
        else:
            logger.debug_rank0("Using fused op grouped_matmul.")
            self.fc1_linear = NativeGroupedLinear(
                self.num_local_experts, config.hidden_size, fc1_output_size_per_partition, config.params_dtype,
            )
            self.fc2_linear = NativeGroupedLinear(
                self.num_local_experts, config.moe_ffn_hidden_size, config.hidden_size, config.params_dtype,
            )

    def _load_from_state_dict(self, state_dict, prefix, *args):
        if isinstance(self.fc1_linear, NativeGroupedLinear):
            for old, new in (("weight1", "fc1_linear.weight"), ("weight2", "fc2_linear.weight")):
                if prefix + old in state_dict and prefix + new not in state_dict:
                    state_dict[prefix + new] = state_dict.pop(prefix + old)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def get_muon_parameter_specs(self) -> dict[str, "MuonParameterSpec"]:
        """Describe the independent matrices packed into fused expert storage."""
        from torch.distributed.tensor import Shard

        from torchturbo.engine.optimizers import (
            ExpertDownComputeView,
            ExpertUpComputeView,
            MuonParameterSpec,
        )

        if transformer_engine_is_available() and self.use_te:
            # GroupedLinear owns separate weights instead of fused expert tensors.
            return {}

        for name, parameter, matrix_rows in (
            ("fc1_linear.weight", self.fc1_linear.weight, self.config.hidden_size),
            ("fc2_linear.weight", self.fc2_linear.weight, self.config.moe_ffn_hidden_size),
        ):
            if parameter.shape[0] % matrix_rows:
                raise ValueError(
                    f"GroupedMLP parameter {name!r} has invalid shape "
                    f"{tuple(parameter.shape)}"
                )
        return {
            "fc1_linear.weight": MuonParameterSpec(
                compute_placement=Shard(0),
                compute_view=ExpertUpComputeView(
                    num_experts=self.fc1_linear.weight.shape[0] // self.config.hidden_size,
                    fused_gate_up=self.config.gated_linear_unit,
                ),
            ),
            "fc2_linear.weight": MuonParameterSpec(
                compute_placement=Shard(0),
                compute_view=ExpertDownComputeView(
                    num_experts=self.fc2_linear.weight.shape[0] // self.config.moe_ffn_hidden_size,
                ),
            ),
        }

    def activation_func_with_probs(
        self, hidden_states: torch.Tensor, probs: torch.Tensor,
    ) -> torch.Tensor:
        """Weight activated expert features before FC2, retaining probability precision."""
        hidden_states = self.activation_func(hidden_states)
        return (hidden_states * probs).to(hidden_states.dtype)

    def bind_virtual_experts(self, load_balancer: "VirtualExpertLoadBalancer") -> None:
        """Use the packed native weight and the shared replica slots for each projection."""
        self._load_balancer = weakref.proxy(load_balancer)
        virtual_experts = weakref.proxy(load_balancer.virtual_experts)
        storage = virtual_experts.storage
        num_owned = storage.num_local_experts

        def bind_fc(fc_layer, forward):
            native = load_balancer.runtime_weights(fc_layer)[0]

            def store_wgrad(dw):
                virtual_experts._on_grouped_wgrad_ready(fc_layer, dw)

            def project(hidden, counts):
                # The planner staged num_replicas host-side behind plan.ready.
                plan = load_balancer._plan
                plan.ready.synchronize()
                wgrad_counts = counts[:num_owned + int(plan.num_replicas)]
                return forward(
                    hidden,
                    counts,
                    weight=(native, storage.slot_weight_view(fc_layer)),
                    wgrad_counts=wgrad_counts,
                    wgrad_store=store_wgrad,
                )

            return project

        for fc_layer, linear in enumerate((self.fc1_linear, self.fc2_linear)):
            linear.forward = bind_fc(fc_layer, linear.forward)

    def forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None]:
        """Apply routing probabilities inside each expert before its second
        linear, skipping the weighting when no probabilities are given."""
        hidden, counts, probs = permuted_local_hidden_states, tokens_per_expert, permuted_probs
        # CUDA grouped_gemm reads host splits, including during checkpoint replay.
        if isinstance(counts, torch.Tensor) and counts.is_cuda:
            counts = counts.cpu()
        manager = self._load_balancer
        if manager is not None:
            hidden, probs = manager.virtual_experts.wrap_expert_inputs(manager, hidden, probs)
        elif transformer_engine_is_available() and self.use_te:
            counts = counts.tolist()
        if probs is None:
            intermediate = self.activation_func(self.fc1_linear(hidden, counts))
            return self.fc2_linear(intermediate, counts), None
        probs = probs.unsqueeze(-1)
        if self.config.moe_apply_probs_on_input:
            assert self.config.moe_router_topk == 1, "`moe_apply_probs_on_input` requires top-k 1."
            hidden = (hidden * probs).to(hidden.dtype)
            probs = torch.ones_like(probs)
        intermediate = self.fc1_linear(hidden, counts)
        intermediate = self.activation_func_with_probs(intermediate, probs)
        return self.fc2_linear(intermediate, counts), None


class MegaMoeGMM(GroupedMLP):
    """Keep GroupedMLP parameters while executing fused expert communication and compute."""

    def __init__(
        self,
        num_local_experts: int,
        config: MoEConfig,
        layer_number: int | None = None,
        *,
        ep_group: torch.distributed.ProcessGroup,
    ) -> None:
        if (
            not config.gated_linear_unit
            or config.activation_func is not F.silu
            or config.moe_apply_probs_on_input
        ):
            raise ValueError("MegaMoE requires SwiGLU with routing probabilities applied before FC2.")
        super().__init__(num_local_experts, use_te=False, config=config, layer_number=layer_number)
        self.context: MegaMoEContext = MegaMoEContext(
            ep_group=ep_group, num_experts=config.num_moe_experts,
            top_k=config.moe_router_topk, swiglu_limit=self.swiglu_limit,
            clamp_after_silu=config.moe_swiglu_clamp_gate_after_activation,
            expert_balance=config.moe_mega_kernel.expert_balance,
            max_tokens_per_rank=config.moe_mega_kernel.max_tokens_per_rank,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        expert_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        """Read live parameters inside the standard module forward boundary."""
        fc1, fc2 = self.fc1_linear, self.fc2_linear
        weights = (
            fc1.weight.view(self.num_local_experts, fc1.in_features, fc1.out_features),
            fc2.weight.view(self.num_local_experts, fc2.in_features, fc2.out_features),
        )
        return ops.mega_moe(
            hidden_states, probs, expert_weights=weights,
            context=self.context, expert_indices=expert_indices, training=self.training,
        ), None
