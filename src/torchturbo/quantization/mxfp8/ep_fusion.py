"""MXFP8 EP training with block-32 payloads and expert-ordered scales."""

import torch
from torch import Tensor

from ..ep_fusion import EPRoute, enable_fused_experts


def _token_blocks(x: Tensor, offsets: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize along the token dimension without crossing expert boundaries."""
    from torchao_ascend.ops.npu import grouped_dynamic_mx_quant

    return grouped_dynamic_mx_quant(x, offsets.int(), dst_type=torch.float8_e4m3fn)


def _restore(payload: Tensor, scale: Tensor) -> Tensor:
    from torch_npu import npu_anti_mx_quant

    return npu_anti_mx_quant(payload, scale, dst_type=torch.bfloat16, src_type=torch.float8_e4m3fn)


class _MXProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, route: "_MXRoute", recipe, dispatch: bool, retain: bool) -> Tensor:
        from torchao_ascend.ops.npu import (
            dynamic_mx_quant,
            dynamic_mx_quant_with_dual_axis,
        )

        xq, xs = dynamic_mx_quant(x.contiguous(), axis=-1, dst_type=recipe.get_key_dtype("inputs"))
        w = weight.to(x.dtype)
        if retain:
            wb, wbs, wq, ws = dynamic_mx_quant_with_dual_axis(w, dst_type=recipe.get_key_dtype("weight"))
        else:
            wq, ws = dynamic_mx_quant(w, axis=-2, dst_type=recipe.get_key_dtype("weight"))
        y, payload = route.matmul(xq, wq, xs, ws, x.dtype, dispatch, retain)
        if retain:
            ctx.route, ctx.dispatch, ctx.weight_dtype = route, dispatch, weight.dtype
            if dispatch:
                # FC1 keeps the received bytes. Only the scales need a separate exchange.
                saved, scale = payload, route.exchange_scales(xs)
            else:
                # FC2 has the original expert inputs locally. Prepare their dW orientation once.
                saved, scale = _token_blocks(x, route.offsets)
            ctx.save_for_backward(saved, scale, wb, wbs)
        return y

    @staticmethod
    def backward(ctx, dy: Tensor) -> tuple:
        from torchao_ascend.ops.npu import (
            dynamic_mx_quant,
            float8_e8m0fnu,
            mx_grouped_matmul,
        )

        saved, scale, wb, wbs = ctx.saved_tensors
        route = ctx.route
        gq, gs = dynamic_mx_quant(dy.contiguous(), axis=-1, dst_type=torch.float8_e4m3fn)
        dx, received = route.matmul(
            gq, wb.transpose(1, 2).contiguous(), gs, wbs.transpose(1, 2).contiguous(),
            dy.dtype, not ctx.dispatch, ctx.needs_input_grad[1],
        )
        dw = None
        if ctx.needs_input_grad[1]:
            # dW contracts over tokens. Reblock only the operand delivered by AllToAllV.
            if ctx.dispatch:
                xq, xs = _token_blocks(_restore(saved, scale), route.offsets)
                grad, grad_scale = _token_blocks(dy, route.offsets)
            else:
                xq, xs = saved, scale
                grad, grad_scale = _token_blocks(_restore(received, route.exchange_scales(gs)), route.offsets)
            dw = mx_grouped_matmul(
                [xq.t()], [grad], scale=[grad_scale], per_token_scale=[xs.transpose(0, 1)],
                group_list=route.offsets, group_type=2, output_dtype=dy.dtype, group_list_type=0,
                scale_dtype=float8_e8m0fnu, per_token_scale_dtype=float8_e8m0fnu, split_item=3,
            )[0].to(ctx.weight_dtype)
        return dx, dw, None, None, None, None


class _MXRoute(EPRoute):
    projection = _MXProjection
    # CANN 9.3 on 950DT can hang in AlltoAllV + MX GMM with permute_out
    # during checkpoint replay at (EP size, local experts) = (2, 32).
    excluded_layouts = ((2, 32),)

    @staticmethod
    def recipe(gmm: torch.nn.Module):
        recipe = gmm.recipe
        if recipe.quant_format != "E4M3" or recipe.block_size != 32 or recipe.enable_fsdp_low_precision_all_gather:
            return None
        return recipe

    @staticmethod
    def quant_options() -> dict:
        from torch_npu import float8_e8m0fnu

        return {
            "gmm_x_quant_mode": 6, "gmm_weight_quant_mode": 6,
            "gmm_x_scale_dtype": float8_e8m0fnu, "gmm_weight_scale_dtype": float8_e8m0fnu,
        }

    def exchange_scales(self, scales: Tensor) -> Tensor:
        # The permutation kernel accepts BF16. Transport each pair of E8M0
        # bytes as a single 16-bit word, with no numeric conversion.
        words = self.exchange(scales.view(torch.bfloat16).squeeze(-1))
        return words.unsqueeze(-1).view(torch.uint8)


def enable_ep_fusion(model: torch.nn.Module) -> int:
    """Enable MXFP8 dispatch on every EP rank after model preparation.

    Returns the number of selected layers. Reblocking the received payload
    for weight gradients adds a rounding step relative to ordinary MXFP8.
    """
    try:
        from torch_npu import npu_anti_mx_quant  # noqa: F401
        from torchao_ascend.ops.npu import (  # noqa: F401
            dynamic_mx_quant,
            dynamic_mx_quant_with_dual_axis,
            grouped_dynamic_mx_quant,
            mx_grouped_matmul,
        )
    except ImportError:
        return 0

    from .expert import MXFP8GroupedGemm

    return enable_fused_experts(model, MXFP8GroupedGemm, _MXRoute)
