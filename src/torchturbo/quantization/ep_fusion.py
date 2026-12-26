"""Shared EP routing for the opt-in CANN quantized grouped projections."""

import os
from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor

from torchturbo.logging import get_logger
from torchturbo.models.modules.comm.comm import all_to_all
from torchturbo.models.modules.moe.experts import GroupedMLP, NativeGroupedLinear
from torchturbo.models.modules.moe.moe_layer import MoELayer
from torchturbo.models.modules.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from torchturbo.ops import ops


@dataclass
class EPRoute:
    """Per-forward metadata. Checkpoint replay must not overwrite a live route."""

    projection: ClassVar[type[torch.autograd.Function]]
    excluded_layouts: ClassVar[tuple[tuple[int, int], ...]] = ()
    group: dist.ProcessGroup
    hcom: str
    send: list[int]
    recv: list[int]
    splits: list[int]
    offsets: Tensor
    output_splits: list[int]
    received_counts: Tensor
    sort_indices: Tensor

    @staticmethod
    def recipe(gmm: torch.nn.Module):
        raise NotImplementedError

    @staticmethod
    def quant_options() -> dict:
        raise NotImplementedError

    def exchange(self, values: Tensor) -> Tensor:
        """Apply the same peer exchange and expert ordering to probabilities and scales."""
        values = all_to_all(self.group, values, self.output_splits, self.splits)
        if self.offsets.numel() > 1:
            values, _ = ops.moe_sort_chunks(values, self.received_counts.ravel(), self.sort_indices)
        return values

    def matmul(
        self, x: Tensor, w: Tensor, xs: Tensor, ws: Tensor, dtype: torch.dtype, dispatch: bool, retain: bool,
    ) -> tuple[Tensor, Tensor | None]:
        import torch_npu

        options = self.quant_options()
        if dispatch:
            y, _, received = torch_npu.npu_alltoallv_quant_gmm(
                x, w, xs, ws, self.hcom, len(self.splits), self.send, self.recv,
                dtype, permute_out_flag=retain, comm_mode="ai_cpu", **options,
            )
            return y, received
        y, _ = torch_npu.npu_quant_gmm_alltoallv(
            x, w, xs, ws, self.hcom, len(self.splits), self.recv, self.send, dtype,
            comm_mode="ai_cpu", **options,
        )
        return y, x

    def project(self, layer: NativeGroupedLinear, x: Tensor, dispatch: bool) -> Tensor:
        weight = layer.weight
        if isinstance(weight, DTensor):
            weight = weight.to_local()
        weight = weight.view(self.offsets.numel(), layer.in_features, layer.out_features)
        return self.projection.apply(x, weight, self, self.recipe(layer.grouped_gemm), dispatch, torch.is_grad_enabled())


def _fused_experts(
    dispatcher: MoEAlltoAllTokenDispatcher, experts: GroupedMLP, tokens: Tensor, probs: Tensor, *,
    hcom: str, route_type: type[EPRoute],
) -> Tensor | None:
    if not experts.training or tokens.dtype != torch.bfloat16:
        return None

    # Every rank must make the same choice, including when one destination is empty.
    size = dispatcher.ep_size
    counts = dispatcher.global_counts.numpy().reshape(size, size, dispatcher.num_local_experts)
    totals = counts.sum(axis=2)
    for rows in (totals.sum(axis=0), totals.sum(axis=1)):
        if rows.min() == 0 or rows.max() >= 52_428_800:
            return None

    # CANN splits larger expert sets by local input size. Different split
    # choices would issue incompatible collectives on the same communicator.
    if dispatcher.num_local_experts > 16:
        per_peer = totals.sum(axis=1) // size
        for width in (experts.fc1_linear.out_features, experts.fc2_linear.in_features):
            small = per_peer * width < 20 * 1024 * 1024
            if small.any() and not small.all():
                return None

    group = dispatcher.ep_group
    rank = dist.get_rank(group)
    route = route_type(
        group=group, hcom=hcom,
        send=counts[rank].ravel().tolist(), recv=counts[:, rank].ravel().tolist(),
        splits=dispatcher.input_splits.tolist(), output_splits=dispatcher.output_splits.tolist(),
        offsets=dispatcher.tokens_per_expert.to(tokens.device, non_blocking=True).cumsum(0),
        received_counts=dispatcher.num_global_tokens_per_local_expert,
        sort_indices=dispatcher.sort_input_by_local_experts,
    )
    probs = route.exchange(probs.unsqueeze(1)).squeeze(1)
    # Enter the module normally so FSDP unshards both packed weights.
    output, _ = experts(tokens, dispatcher.tokens_per_expert, probs, ep_project=route.project)
    return output


def _eligible(layer: MoELayer, gmm_type: type, route_type: type[EPRoute]) -> bool:
    dispatcher = layer.token_dispatcher
    experts = layer.experts
    if (
        not isinstance(dispatcher, MoEAlltoAllTokenDispatcher)
        # Both CANN directions bound the peer-by-expert split lists to 256.
        or dispatcher.ep_size not in (2, 4, 8, 16, 32, 64, 128, 256)
        or not 0 < dispatcher.num_local_experts <= 32
        or dispatcher.ep_size * dispatcher.num_local_experts > 256
        or (dispatcher.ep_size, dispatcher.num_local_experts) in route_type.excluded_layouts
        or not 2 <= layer.config.moe_router_topk <= 8
        or layer.config.moe_apply_probs_on_input
        or not isinstance(experts, GroupedMLP)
    ):
        return False
    for fc in (experts.fc1_linear, experts.fc2_linear):
        if (
            type(fc) is not NativeGroupedLinear
            or not isinstance(fc.grouped_gemm, gmm_type)
            or not fc.weight.requires_grad
            or max(fc.in_features, fc.out_features) >= 65_536
            or fc.in_features % 64
            or fc.out_features % 64
        ):
            return False
        # Older TorchAO recipes always use FP8 for both gradients.
        recipe = route_type.recipe(fc.grouped_gemm)
        if recipe is None or not getattr(recipe, "dgrad", True) or not getattr(recipe, "wgrad", True):
            return False
    return True


def enable_fused_experts(model: torch.nn.Module, gmm_type: type, route_type: type[EPRoute]) -> int:
    """Enable fused dispatch on converted experts after model preparation.

    Call on every EP rank before training. Returns the number of selected layers.
    """
    if not dist.is_initialized() or os.environ.get("HCCL_OP_EXPANSION_MODE", "AI_CPU").upper() != "AI_CPU":
        return 0
    try:
        from torch_npu import npu_alltoallv_quant_gmm, npu_quant_gmm_alltoallv  # noqa: F401
    except ImportError:
        return 0

    enabled = 0
    for layer in model.modules():
        if not isinstance(layer, MoELayer) or not _eligible(layer, gmm_type, route_type):
            continue
        dispatcher = layer.token_dispatcher
        device = dispatcher.device_runtime.device
        if device.type != "npu" or not torch.npu.get_device_name().startswith("Ascend950"):
            continue
        if not torch.version.cann.startswith("9.3."):
            continue
        group = dispatcher.ep_group
        hcom = group._get_backend(device).get_hccl_comm_name(dist.get_rank(group))
        dispatcher.fused_experts = partial(_fused_experts, hcom=hcom, route_type=route_type)
        enabled += 1
    get_logger(__name__).info_rank0("Enabled %s EP fusion on %d expert layers.", gmm_type.__name__, enabled)
    return enabled
