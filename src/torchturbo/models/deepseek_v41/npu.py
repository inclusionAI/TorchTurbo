"""Optional Ascend training kernels scoped to DeepSeek V4.1."""

import os
from collections.abc import Collection
from functools import partial
from types import MethodType, ModuleType

import torch

from ...engine.config import EngineConfig, MixedPrecisionPolicy
from ...ops import get_ops, ops
from ...runtime import get_device_runtime
from .configuration_deepseek_v41 import DeepseekV41TextConfig
from .modeling_deepseek_v41 import (
    DeepseekV41Compressor,
    DeepseekV41DecoderLayer,
    DeepseekV41Expert,
    DeepseekV41GroupedMLP,
    DeepseekV41RMSNorm,
    HcPost,
)
from .packed_metadata import metadata_from_segments


DISPATCH_FUSIONS = {
    "rms_norm": ("rms_norm", "npu_rms_norm"),
    "gated_activation": ("swiglu", "npu_fused_swiglu"),
}


def _mhc_ops(*names: str) -> ModuleType:
    import cann_ops_transformer

    for name in names:
        # Vendor wheels register entry points on this module at import time.
        if not callable(getattr(cann_ops_transformer, name, None)):
            raise RuntimeError(f"DeepSeek V4.1 requires the CANN {name} operator.")
    return cann_ops_transformer


def check_fused_ops(config: DeepseekV41TextConfig, enabled: Collection[str]) -> None:
    """Check the requested kernels and the arch22 backward shape contract."""
    if "mhc_pre" in enabled or "mhc_post" in enabled:
        if config.hc_mult != 4 or config.hidden_size % 128:
            raise ValueError("Fused mHC requires hc_mult=4 and hidden_size divisible by 128.")
    if "mhc_pre" in enabled:
        if config.hc_sinkhorn_iters != 20:
            raise ValueError("Fused mHC pre-mixing requires hc_sinkhorn_iters=20.")
        _mhc_ops("mhc_pre_sinkhorn_premix", "mhc_pre_sinkhorn_premix_backward")
    if "mhc_post" in enabled:
        import cann_ops_transformer  # noqa: F401 -- Registers the torch.ops namespace.

        namespace = torch.ops.cann_ops_transformer
        if not all(callable(getattr(namespace, name, None)) for name in ("mhc_post", "mhc_post_backward")):
            raise RuntimeError("DeepSeek V4.1 requires the CANN mhc_post forward and backward operators.")
    if "rms_norm" in enabled or "gated_activation" in enabled:
        import torch_npu

        if "rms_norm" in enabled and not callable(torch_npu.npu_rms_norm):
            raise RuntimeError("DeepSeek V4.1 requires torch_npu.npu_rms_norm.")
        if "gated_activation" in enabled and not callable(torch_npu.npu_swiglu):
            raise RuntimeError("DeepSeek V4.1 requires torch_npu.npu_swiglu.")


def resolve_fused_ops(config: DeepseekV41TextConfig, engine: EngineConfig) -> tuple[str, ...]:
    """Resolve the compatible training fusions under the Engine auto policy."""
    if engine.mixed_precision is not MixedPrecisionPolicy.BF16:
        return ()

    candidates = ("rms_norm", "mhc_pre", "mhc_post", "gated_activation")
    selected = []
    for name in candidates:
        try:
            if name in DISPATCH_FUSIONS:
                op, provider = DISPATCH_FUSIONS[name]
                if engine.ops.overrides.get(op, provider) != provider:
                    continue
                get_ops().get_impl(op, impl=provider)
            check_fused_ops(config, (name,))
        except (AttributeError, ImportError, OSError, RuntimeError, ValueError):
            continue
        selected.append(name)

    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        # Every rank must select the same fusions.
        local = torch.tensor([int(name in selected) for name in candidates],
                             device=get_device_runtime().device, dtype=torch.int32)
        torch.distributed.all_reduce(local, op=torch.distributed.ReduceOp.MIN)
        return tuple(name for name, available in zip(candidates, local.tolist(), strict=True) if available)
    return tuple(selected)


def _check_mhc_input(x: torch.Tensor) -> None:
    if x.ndim != 4 or x.size(-2) != 4 or x.size(-1) % 128:
        raise ValueError("Fused mHC requires a BSND tensor with N=4 and D divisible by 128.")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Fused mHC residual streams must use BF16 or FP16.")


class _MhcPre(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, phi, alpha, bias, premix, hc_eps, norm_eps):
        kernels = _mhc_ops("mhc_pre_sinkhorn_premix")
        hin, post, residual, pre, before_norm, inv_rms, sums, norm = kernels.mhc_pre_sinkhorn_premix(
            x, phi, alpha, bias, premix, 4, 20, hc_eps, norm_eps, True,
        )
        ctx.save_for_backward(x, phi, alpha, bias, pre, before_norm, inv_rms, sums, norm, premix)
        ctx.hc_eps = hc_eps
        return hin, post, residual, pre

    @staticmethod
    def backward(ctx, grad_hin, grad_post, grad_residual, grad_pre):
        kernels = _mhc_ops("mhc_pre_sinkhorn_premix_backward")
        *saved, premix = ctx.saved_tensors
        grads = kernels.mhc_pre_sinkhorn_premix_backward(
            grad_hin.contiguous(), grad_post.contiguous(), grad_residual.contiguous(),
            *saved, premix, grad_pre.contiguous(), ctx.hc_eps,
        )
        return (*grads, None, None)


class _MhcPost(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, comb, x, post):
        ctx.save_for_backward(residual, comb, x, post)
        return torch.ops.cann_ops_transformer.mhc_post(residual, comb, x, post)

    @staticmethod
    def backward(ctx, grad_output):
        return torch.ops.cann_ops_transformer.mhc_post_backward(grad_output.contiguous(), *ctx.saved_tensors)


def _fused_mhc_pre(self, x, fn, scale, base, premix):
    _check_mhc_input(x)
    b, s, n, d = x.shape
    if fn.shape != ((2 + n) * n, n * d) or scale.shape != (3,) or base.shape != ((2 + n) * n,):
        raise ValueError("Fused mHC received incompatible projection, scale or bias shapes.")
    if premix.shape != (b, s, n) or premix.dtype != torch.float32:
        raise ValueError("Fused mHC requires an FP32 delayed mix with shape [B,S,N].")
    hin, post, residual, pre = _MhcPre.apply(
        x.contiguous(), fn.float().contiguous(), scale.float().contiguous(),
        base.float().contiguous(), premix.contiguous(), self.hc.hc_split_sinkhorn.hc_eps, self.hc.norm_eps,
    )
    return hin, post, residual.reshape(b, s, n, n), pre


def _fused_mhc_post(self, x, residual, post, comb):
    _check_mhc_input(residual)
    b, s, n, d = residual.shape
    if x.shape != (b, s, d) or x.dtype != residual.dtype:
        raise ValueError("Fused mHC post requires matching [B,S,D] sublayer streams.")
    if post.shape != (b, s, n) or comb.shape != (b, s, n, n):
        raise ValueError("Fused mHC post received incompatible mixing coefficient shapes.")
    if post.dtype != torch.float32 or comb.dtype != torch.float32:
        raise ValueError("Fused mHC post requires FP32 mixing coefficients.")
    return _MhcPost.apply(residual.contiguous(), comb.contiguous(), x.contiguous(), post.contiguous())


def _fused_rms_norm(self, x):
    return ops.rms_norm(x, self.weight.float(), self.variance_epsilon, impl="npu_rms_norm")


def _fused_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = gate.float(), up.float()
    if limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    # The NPU kernel accepts FP32. Keep expert probabilities in FP32 until FC2.
    return ops.swiglu(torch.cat((gate, up), dim=-1), impl="npu_fused_swiglu")


def _fused_shared_activation(self, gate, up):
    return _fused_swiglu(gate, up, self.swiglu_limit)


def _fused_grouped_activation(self, hidden_states, probs):
    if hidden_states.numel() == 0:
        # Experts with no assigned tokens still need a differentiable result.
        return DeepseekV41GroupedMLP.activation_func_with_probs(self, hidden_states, probs)
    gate, up = hidden_states.chunk(2, dim=-1)
    return (_fused_swiglu(gate, up, self.swiglu_limit) * probs).to(hidden_states.dtype)


def install_fused_ops(model: torch.nn.Module, enabled: Collection[str]) -> None:
    """Bind model-local methods without replacing parameters or FSDP units."""
    for module in model.modules():
        if "rms_norm" in enabled and isinstance(module, DeepseekV41RMSNorm):
            module.forward = MethodType(_fused_rms_norm, module)
        if "mhc_pre" in enabled and isinstance(module, DeepseekV41DecoderLayer):
            module._hc_pre = MethodType(_fused_mhc_pre, module)
        if "mhc_post" in enabled and isinstance(module, HcPost):
            module.forward = MethodType(_fused_mhc_post, module)
        if "gated_activation" in enabled:
            if isinstance(module, DeepseekV41Expert):
                module._activate = MethodType(_fused_shared_activation, module)
            if isinstance(module, DeepseekV41GroupedMLP):
                module.activation_func_with_probs = MethodType(_fused_grouped_activation, module)


# CANN CSA2 compressor

_BLOCK_SIZE = 128


def _block_table(lengths: list[int], ratio: int) -> tuple[torch.Tensor, int]:
    # Follow the PR82 CANN prefill layout. The vendor kernel needs scratch
    # pages around the initial and final complete pooling blocks.
    width = (max(lengths) + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    table = torch.zeros(len(lengths), width, dtype=torch.int32)
    next_page = 1
    capacity = table.numel()
    for segment, length in enumerate(lengths):
        read_end = min(ratio, length)
        write_start = max(length // ratio * ratio - ratio, 0)
        write_end = length
        for start, end in ((0, read_end), (write_start, write_end)):
            for column in range(start // _BLOCK_SIZE, (end - 1) // _BLOCK_SIZE + 1):
                if next_page < capacity and table[segment, column] == 0:
                    table[segment, column] = next_page
                    next_page += 1
    return table, next_page


def compress_cann(kernel, x, wkv, wgate, norm, boundaries, num_blocks, head_dim, eps):
    """Return the compact BF16 pre-RoPE latent, using the vendor autograd pair."""
    from torch_npu import npu_rms_norm

    ratio = 2
    table, num_pages = _block_table(boundaries.diff().tolist(), ratio)
    state = x.new_zeros((num_pages, _BLOCK_SIZE, 2 * head_dim), dtype=torch.float32)
    ape = x.new_zeros((ratio, head_dim), dtype=torch.float32)
    latent = kernel(
        x, wkv.to(torch.bfloat16).contiguous(), wgate.to(torch.bfloat16).contiguous(),
        state, ape, ratio, state_block_table=table.to(x.device),
        cu_seqlens=boundaries.to(x.device), seqused=None, start_pos=None, coff=1, cache_mode=1,
    )
    return npu_rms_norm(latent[:num_blocks], norm.float().contiguous(), eps)[0]


def select_compressor(hidden_size: int):
    """Return a CANN forward when its training shape and dependency are supported."""
    disabled = os.environ.get("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", "").lower() in ("1", "true", "yes")
    if disabled or not 1024 <= hidden_size <= 10240 or hidden_size % 512:
        return None
    try:
        from cann_ops_transformer import compressor
        from torch_npu import npu_rms_norm
    except (ImportError, OSError):
        return None
    if not callable(compressor) or not callable(npu_rms_norm):
        return None
    return partial(compress_csa2, cann=compressor)


def compress_csa2(
    self: DeepseekV41Compressor,
    x: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    cann,
) -> torch.Tensor:
    """Emit pre-RoPE BF16 complete blocks in global packed order."""
    if self.compress_ratio != 2 or x.dtype != torch.bfloat16 or x.size(0) != 1:
        raise ValueError("Fused CSA2 compressor requires a packed BF16 row and compression ratio 2.")
    # The vendor kernel expects the validated packed prefix. Build its metadata
    # on the host, avoiding device index-selection immediately before the call.
    boundaries = metadata_from_segments(attention_mask.cpu()).cu_seqlens
    num_blocks = int((boundaries.diff() // 2).sum())
    if num_blocks == 0:
        return DeepseekV41Compressor.forward(self, x, attention_mask, position_ids)
    valid_tokens = int(boundaries[-1])
    tokens = x[0, :valid_tokens].contiguous()
    return compress_cann(
        cann, tokens, self.wkv.weight, self.wgate.weight, self.norm.weight,
        boundaries, num_blocks, self.head_dim, self.norm.variance_epsilon,
    ).unsqueeze(0)
