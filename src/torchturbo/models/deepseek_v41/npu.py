"""Packed training constraints and operator adapters for DeepSeek V4.1."""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING

import torch

from ...engine.config import EngineConfig, MixedPrecisionPolicy
from ...ops import OpImpl, OpImplKind, OpPolicy, get_ops, ops
from ...runtime import TurboDevice, get_device_runtime
from .configuration_deepseek_v41 import DeepseekV41TextConfig
from .modeling_deepseek_v41 import (
    DeepseekV41DecoderLayer,
    DeepseekV41RMSNorm,
    HcPost,
)

if TYPE_CHECKING:
    from .model import TurboDeepseekV41ForCausalLM


def _validate_packed_layout(impl: OpImpl, **layout) -> None:
    # Only providers with additional layout constraints opt into startup validation.
    validate = getattr(impl, "validate_packed_layout", None)
    if validate is not None:
        validate(**layout)


def validate_training(
    text: DeepseekV41TextConfig, engine_config: EngineConfig, sp_size: int,
) -> None:
    """Check dependencies collectively before the first packed training step."""
    if text.hc_sinkhorn_iters != 20 and "mhc_pre_sinkhorn_premix" in engine_config.ops.overrides:
        raise ValueError("An explicit mhc_pre_sinkhorn_premix override requires hc_sinkhorn_iters=20.")
    kl = bool(text.indexer_kl_loss_coeff)
    if not kl and "sli_kl_loss" in engine_config.ops.overrides:
        raise ValueError("Explicit Indexer KL overrides require a positive indexer_kl_loss_coeff.")
    if kl and not text.index_source_layer_ids:
        raise ValueError("Indexer KL requires an Indexer source layer.")
    native = engine_config.ops.policy is OpPolicy.NATIVE
    if get_device_runtime().turbo_device is not TurboDevice.NPU:
        if sp_size > 1:
            raise NotImplementedError("DeepSeek V4.1 Native training requires SP=1.")
        if kl and not native:
            raise ValueError("Indexer KL requires the fused sparse attention and Lightning Indexer path or native policy.")
        return

    dispatcher = get_ops()
    dtype = torch.bfloat16 if engine_config.mixed_precision is MixedPrecisionPolicy.BF16 else torch.float32
    mla = dispatcher.get_impl("sparse_flash_mla")
    if sp_size > 1 and mla.op_spec().kind is OpImplKind.NATIVE:
        raise NotImplementedError("DeepSeek V4.1 sequence parallelism requires fused sparse attention.")
    _validate_packed_layout(
        mla, dtype=dtype, head_dim=text.head_dim, window=text.sliding_window,
        heads=text.num_attention_heads, ratios=text.compress_ratios, topk=text.index_topk,
    )
    if not text.index_source_layer_ids:
        return
    indexer = dispatcher.get_impl("lightning_indexer_v2")
    source = text.candidate_source_layer_id
    layout = dict(
        dtype=dtype, head_dim=text.index_head_dim, topk=text.index_topk,
        candidate_topk_blocks=text.candidate_topk_blocks if source >= 0 else None,
        candidate_block_size=text.candidate_block_size,
    )
    _validate_packed_layout(indexer, **layout)
    if source >= 0 and any(layer > source for layer in text.index_source_layer_ids):
        _validate_packed_layout(dispatcher.get_impl("sparse_lightning_indexer"), **layout)
    if not kl:
        return
    kl_impl = dispatcher.get_impl("sli_kl_loss")
    if kl_impl.op_spec().kind is OpImplKind.NATIVE:
        if native and sp_size == 1:
            return
        raise RuntimeError("Indexer KL requires a fused provider for op='sli_kl_loss'.")
    _validate_packed_layout(kl_impl, dtype=dtype, head_dim=text.index_head_dim, topk=text.index_topk)
    if mla.op_spec().kind is OpImplKind.NATIVE or indexer.op_spec().kind is OpImplKind.NATIVE:
        raise ValueError("Indexer KL requires the fused sparse attention and Lightning Indexer path.")


def apply_patches(model: TurboDeepseekV41ForCausalLM) -> None:
    """Bind the same public operator entries for native and fused implementations."""
    text = model.config.text_config
    for module in model.modules():
        if isinstance(module, DeepseekV41RMSNorm):
            module.forward = MethodType(_rms_norm, module)
        elif isinstance(module, DeepseekV41DecoderLayer) and text.hc_sinkhorn_iters == 20:
            # The premix operator has a fixed 20-step Sinkhorn contract.
            _check_mhc_parameters(module, text.hidden_size)
            module._hc_pre = MethodType(_mhc_pre, module)
        elif isinstance(module, HcPost):
            module.forward = MethodType(_mhc_post, module)


def _check_mhc_parameters(layer: DeepseekV41DecoderLayer, hidden_size: int) -> None:
    n = layer.hc_mult
    mixes = (2 + n) * n
    for fn, scale, base in (
        (layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base),
        (layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base),
    ):
        if fn.shape != (mixes, n * hidden_size) or scale.shape != (3,) or base.shape != (mixes,):
            raise ValueError(f"mHC received incompatible parameter shapes in layer {layer.layer_idx}.")


def _mhc_pre(self, x, fn, scale, base, premix):
    b, s, n, _ = x.shape
    if premix.shape != (b, s, n) or premix.dtype != torch.float32:
        raise ValueError("mHC requires an FP32 delayed mix with shape [B,S,N].")
    hin, post, residual, pre = ops.mhc_pre_sinkhorn_premix(
        x.contiguous(), fn.float().contiguous(), scale.float().contiguous(),
        base.float().contiguous(), premix.contiguous(), self.hc.hc_split_sinkhorn.hc_eps, self.hc.norm_eps,
    )
    return hin, post, residual.reshape(b, s, n, n), pre


def _mhc_post(self, x, residual, post, comb):
    b, s, n, d = residual.shape
    if x.shape != (b, s, d) or x.dtype != residual.dtype:
        raise ValueError("mHC post requires matching [B,S,D] sublayer streams.")
    if post.shape != (b, s, n) or comb.shape != (b, s, n, n):
        raise ValueError("mHC post received incompatible mixing coefficient shapes.")
    if post.dtype != torch.float32 or comb.dtype != torch.float32:
        raise ValueError("mHC post requires FP32 mixing coefficients.")
    return ops.mhc_post(residual.contiguous(), comb.contiguous(), x.contiguous(), post.contiguous())


def _rms_norm(self, x):
    # Scale in FP32 before rounding the result to the residual dtype.
    return ops.rms_norm(x.float(), self.weight.float(), self.variance_epsilon).to(x.dtype)
