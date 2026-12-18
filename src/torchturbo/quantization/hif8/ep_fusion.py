"""HiFloat8 EP training with CANN AllToAllV + grouped matrix products."""

import os
from dataclasses import dataclass
from functools import partial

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


def _quantize(x: Tensor, limit: float) -> tuple[Tensor, Tensor]:
    from torchao_ascend.ops.npu import hifloat8_dynamic_quant

    data, scale = hifloat8_dynamic_quant(x.contiguous(), dst_type_max=limit)
    return data, scale.reshape(1)


@dataclass
class _Route:
    """Per-forward metadata. Checkpoint replay must not overwrite a live route."""

    group: dist.ProcessGroup
    hcom: str
    send: list[int]
    recv: list[int]
    splits: list[int]
    offsets: Tensor

    def quantize_for_dispatch(self, x: Tensor, limit: float) -> tuple[Tensor, Tensor]:
        """Use the maximum over each destination's batch before exchanging bytes."""
        import torch_npu

        x = x.contiguous()
        with torch.autocast(device_type="npu", enabled=False):
            row_max = torch.linalg.vector_norm(x, ord=float("inf"), dim=1).float()
        maxima = torch.stack([
            chunk.amax() if chunk.numel() else row_max.new_zeros(())
            for chunk in row_max.split(self.splits)
        ])
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=self.group)
        scales = torch.where(maxima > 0, maxima / limit, 1.0)
        rows = torch.repeat_interleave(
            scales, torch.tensor(self.splits, device=x.device), output_size=x.shape[0],
        )
        payload = torch_npu.npu_quantize(x, rows, None, torch_npu.hifloat8, axis=0, div_mode=True)
        rank = dist.get_rank(self.group)
        return payload, scales[rank:rank + 1]

    def matmul(
        self, x: Tensor, w: Tensor, xs: Tensor, ws: Tensor, dtype: torch.dtype, dispatch: bool, retain: bool,
    ) -> tuple[Tensor, Tensor | None]:
        import torch_npu

        options = {
            "gmm_x_quant_mode": 1, "gmm_weight_quant_mode": 1, "comm_mode": "ai_cpu",
            "gmm_x_dtype": torch_npu.hifloat8, "gmm_weight_dtype": torch_npu.hifloat8,
        }
        if dispatch:
            y, _, received = torch_npu.npu_alltoallv_quant_gmm(
                x, w, xs, ws, self.hcom, len(self.splits), self.send, self.recv,
                dtype, permute_out_flag=retain, **options,
            )
            return y, received
        y, _ = torch_npu.npu_quant_gmm_alltoallv(
            x, w, xs, ws, self.hcom, len(self.splits), self.recv, self.send, dtype, **options,
        )
        return y, x

    def project(self, layer: NativeGroupedLinear, x: Tensor, dispatch: bool) -> Tensor:
        weight = layer.weight
        if isinstance(weight, DTensor):
            weight = weight.to_local()
        weight = weight.view(self.offsets.numel(), layer.in_features, layer.out_features)
        return _EPProjection.apply(x, weight, self, layer.grouped_gemm.config, dispatch, torch.is_grad_enabled())


class _EPProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, route: _Route, recipe, dispatch: bool, retain: bool) -> Tensor:
        quantize = route.quantize_for_dispatch if dispatch else _quantize
        xq, xs = quantize(x, recipe.input_dst_type_max)
        wq, ws = _quantize(weight.to(x.dtype), recipe.weight_dst_type_max)
        y, payload = route.matmul(xq, wq, xs, ws, x.dtype, dispatch, retain)
        if retain:
            ctx.route, ctx.dispatch = route, dispatch
            ctx.weight_dtype, ctx.grad_max = weight.dtype, recipe.grad_dst_type_max
            # FC1 retains the received expert-major bytes. FC2 already owns them.
            ctx.save_for_backward(payload, xs, wq, ws)
        return y

    @staticmethod
    def backward(ctx, dy: Tensor) -> tuple:
        from torchao_ascend.ops.npu import hifloat8_grouped_matmul

        xq, xs, wq, ws = ctx.saved_tensors
        route = ctx.route
        quantize = _quantize if ctx.dispatch else route.quantize_for_dispatch
        gq, gs = quantize(dy, ctx.grad_max)
        # Reverse the exchange for dX and reuse its expert-major gradient for dW.
        dx, grad = route.matmul(
            gq, wq.transpose(1, 2).contiguous(), gs, ws, dy.dtype, not ctx.dispatch, ctx.needs_input_grad[1],
        )
        dw = None
        if ctx.needs_input_grad[1]:
            groups = route.offsets.numel()
            dw = hifloat8_grouped_matmul(
                xq.t(), grad,
                scale=[gs.expand(groups).contiguous()], per_token_scale=[xs.expand(groups).contiguous()],
                group_list=route.offsets, group_type=2, output_dtype=dy.dtype,
            ).to(ctx.weight_dtype)
        return dx, dw, None, None, None, None


def _fused_experts(
    dispatcher: MoEAlltoAllTokenDispatcher, experts: GroupedMLP, tokens: Tensor, probs: Tensor, *, hcom: str,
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

    group = dispatcher.ep_group
    rank = dist.get_rank(group)
    route = _Route(
        group, hcom, counts[rank].ravel().tolist(), counts[:, rank].ravel().tolist(),
        dispatcher.input_splits.tolist(), dispatcher.tokens_per_expert.to(tokens.device, non_blocking=True).cumsum(0),
    )
    probs = all_to_all(group, probs, dispatcher.output_splits, dispatcher.input_splits)
    if dispatcher.num_local_experts > 1:
        probs, _ = ops.moe_sort_chunks(
            probs.unsqueeze(1), dispatcher.num_global_tokens_per_local_expert.ravel(),
            dispatcher.sort_input_by_local_experts,
        )
        probs = probs.squeeze(1)
    # Enter the module normally so FSDP unshards both packed weights.
    output, _ = experts(tokens, dispatcher.tokens_per_expert, probs, ep_project=route.project)
    return output


def _eligible(layer: MoELayer, gmm_type: type) -> bool:
    dispatcher = layer.token_dispatcher
    experts = layer.experts
    if (
        not isinstance(dispatcher, MoEAlltoAllTokenDispatcher)
        or dispatcher.ep_size != 8
        or not 0 < dispatcher.num_local_experts <= 32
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
        ):
            return False
        # Older TorchAO recipes always use HiFloat8 for both gradients.
        recipe = fc.grouped_gemm.config
        if not getattr(recipe, "dgrad", True) or not getattr(recipe, "wgrad", True):
            return False
    return True


def enable_ep_fusion(model: torch.nn.Module) -> int:
    """Enable fused dispatch on converted HiFloat8 experts after model preparation.

    Call on every EP rank before training. Returns the number of selected layers.
    """
    if not dist.is_initialized() or os.environ.get("HCCL_OP_EXPANSION_MODE", "AI_CPU").upper() != "AI_CPU":
        return 0
    try:
        from torch_npu import npu_alltoallv_quant_gmm, npu_quant_gmm_alltoallv  # noqa: F401
        from torchao.hifloat8 import HiFloat8GMM
        from torchao_ascend.ops.npu import (  # noqa: F401
            hifloat8_dynamic_quant,
            hifloat8_grouped_matmul,
        )
    except ImportError:
        return 0

    enabled = 0
    for layer in model.modules():
        if not isinstance(layer, MoELayer) or not _eligible(layer, HiFloat8GMM):
            continue
        dispatcher = layer.token_dispatcher
        device = dispatcher.device_runtime.device
        if device.type != "npu" or not torch.npu.get_device_name().startswith("Ascend950"):
            continue
        if not torch.version.cann.startswith("9.3."):
            continue
        group = dispatcher.ep_group
        hcom = group._get_backend(device).get_hccl_comm_name(dist.get_rank(group))
        dispatcher.fused_experts = partial(_fused_experts, hcom=hcom)
        enabled += 1
    get_logger(__name__).info_rank0("Enabled HiFloat8 EP fusion on %d expert layers.", enabled)
    return enabled
