"""HiFloat8 EP training with a shared scale per destination."""

import torch
import torch.distributed as dist
from torch import Tensor

from ..ep_fusion import EPRoute, enable_fused_experts


def _quantize(x: Tensor, limit: float) -> tuple[Tensor, Tensor]:
    from torchao_ascend.ops.npu import hifloat8_dynamic_quant

    data, scale = hifloat8_dynamic_quant(x.contiguous(), dst_type_max=limit)
    return data, scale.reshape(1)


class _EPProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, route: "_HiFloat8Route", recipe, dispatch: bool, retain: bool) -> Tensor:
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


class _HiFloat8Route(EPRoute):
    projection = _EPProjection

    @staticmethod
    def recipe(gmm: torch.nn.Module):
        return gmm.config

    @staticmethod
    def quant_options() -> dict:
        import torch_npu

        return {
            "gmm_x_quant_mode": 1, "gmm_weight_quant_mode": 1,
            "gmm_x_dtype": torch_npu.hifloat8, "gmm_weight_dtype": torch_npu.hifloat8,
        }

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


def enable_ep_fusion(model: torch.nn.Module) -> int:
    """Opt in on every EP rank after model preparation. Return the selected layer count."""
    try:
        from torchao.hifloat8 import HiFloat8GMM
        from torchao_ascend.ops.npu import (  # noqa: F401
            hifloat8_dynamic_quant,
            hifloat8_grouped_matmul,
        )
    except ImportError:
        return 0
    return enable_fused_experts(model, HiFloat8GMM, _HiFloat8Route)
