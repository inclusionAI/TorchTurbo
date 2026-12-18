"""Optional Ascend training kernels scoped to DeepSeek V4.1."""

import os
from collections import defaultdict
from collections.abc import Callable, Collection
from functools import partial
from importlib.metadata import entry_points
from inspect import signature
from types import MethodType, ModuleType
from typing import Any, NamedTuple

import torch
from torch import nn

from ...engine.config import EngineConfig, MixedPrecisionPolicy
from ...ops import get_ops, ops
from ...runtime import get_device_runtime
from .configuration_deepseek_v41 import DeepseekV41TextConfig
from .modeling_deepseek_v41 import (
    DeepseekV41Compressor,
    DeepseekV41DecoderLayer,
    DeepseekV41Indexer,
    DeepseekV41Expert,
    DeepseekV41GroupedMLP,
    DeepseekV41RMSNorm,
    HcPost,
    SequenceParallelContext,
)
from .packed_metadata import PackedAttentionMetadata, metadata_from_segments


DISPATCH_FUSIONS = {
    "rms_norm": ("rms_norm", "npu_rms_norm"),
    "gated_activation": ("swiglu", "npu_fused_swiglu"),
    "sparse_attention": ("sparse_flash_mla", "npu_sparse_flash_mla"),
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


class NpuFusionPlan(NamedTuple):
    enabled: tuple[str, ...]
    compressor: Callable[..., torch.Tensor] | None = None


def resolve_fused_ops(config: DeepseekV41TextConfig, engine: EngineConfig) -> NpuFusionPlan:
    """Resolve the compatible training fusions under the Engine auto policy."""
    if engine.mixed_precision is not MixedPrecisionPolicy.BF16:
        return NpuFusionPlan(())

    candidates = (
        "rms_norm", "mhc_pre", "mhc_post", "gated_activation",
        "sparse_attention", "lightning_indexer", "csa2_compressor",
    )
    selected = []
    compressor = None
    for name in candidates:
        try:
            if name in DISPATCH_FUSIONS:
                op, provider = DISPATCH_FUSIONS[name]
                if engine.ops.overrides.get(op, provider) != provider:
                    continue
                get_ops().get_impl(op, impl=provider)
            if name == "sparse_attention":
                check_mla_config(config, engine.mixed_precision)
            elif name == "lightning_indexer":
                if (
                    "sparse_attention" not in selected
                    or config.index_head_dim != 128
                    or not any(
                        0 <= i < len(config.compress_ratios) and config.compress_ratios[i] > 0
                        for i in config.index_source_layer_ids
                    )
                ):
                    continue
                check_indexer_kernels(config)
            elif name == "csa2_compressor":
                if "sparse_attention" not in selected or not _has_csa2_source(config):
                    continue
                compressor = select_compressor(config.hidden_size)
                if compressor is None:
                    continue
            else:
                check_fused_ops(config, (name,))
        except (AttributeError, ImportError, OSError, RuntimeError, ValueError):
            continue
        selected.append(name)

    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        # Every rank must agree on the fused training path.
        local = torch.tensor([int(name in selected) for name in candidates],
                             device=get_device_runtime().device, dtype=torch.int32)
        torch.distributed.all_reduce(local, op=torch.distributed.ReduceOp.MIN)
        selected = [name for name, available in zip(candidates, local.tolist(), strict=True) if available]
    if "csa2_compressor" not in selected:
        compressor = None
    return NpuFusionPlan(tuple(selected), compressor)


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


# Packed sparse MLA

class _AttentionPart(NamedTuple):
    query: torch.Tensor
    original: torch.Tensor
    compressed: torch.Tensor | None
    indices: torch.Tensor | None
    residual: int
    query_slice: slice


def check_mla_kernels() -> None:
    """Require the DeepSeek forward and grad wheels, including metadata."""
    import cann_ops_transformer

    vendor_entry_points = entry_points(group="cann_ops_transformer.ops")
    for name, wheel in (
        ("sparse_flash_mla", "cann_ops_transformer_dsv41_smla"),
        ("sparse_flash_mla_grad", "cann_ops_transformer_dsv41_smlag"),
    ):
        if not any(ep.name == name and ep.value.startswith(wheel) for ep in vendor_entry_points):
            raise RuntimeError(f"DeepSeek V4.1 requires the {wheel} vendor wheel.")
        if not all(callable(getattr(cann_ops_transformer, op, None)) for op in (name, f"{name}_metadata")):
            raise RuntimeError(f"DeepSeek V4.1 requires {name} and its metadata kernel.")


def check_mla_config(config: DeepseekV41TextConfig, precision: MixedPrecisionPolicy) -> None:
    """Validate the existing CANN TND provider's DSV4.1 discrete choices."""
    if precision is not MixedPrecisionPolicy.BF16:
        raise ValueError("Fused DeepSeek V4.1 MLA requires BF16 Engine mixed precision.")
    if config.head_dim != 512 or config.sliding_window != 128:
        raise ValueError("Fused MLA requires head_dim=512 and sliding_window=128.")
    if config.num_attention_heads not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("Fused MLA received an unsupported query head count.")
    if set(config.compress_ratios) - {0, 1, 2, 4} or config.index_topk > 8192:
        raise ValueError("Fused MLA requires ratios 0, 1, 2, or 4 and top-k at most 8192.")
    check_mla_kernels()


def _cumulative(parts: list[torch.Tensor]) -> torch.Tensor:
    lengths = parts[0].new_tensor([0, *(part.size(0) for part in parts)], dtype=torch.int32)
    return lengths.cumsum(0, dtype=torch.int32)


def _pack(parts: list[torch.Tensor]) -> torch.Tensor:
    return parts[0] if len(parts) == 1 else torch.cat(parts)


class _ContiguousAttentionGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value

    @staticmethod
    def backward(ctx, grad):
        return grad.contiguous()


def packed_sparse_attention(
    q: torch.Tensor,
    original: torch.Tensor,
    compressed: torch.Tensor | None,
    indices: torch.Tensor | None,
    sinks: torch.Tensor,
    scale: float,
    ratio: int,
    metadata: PackedAttentionMetadata,
    sp_rank: int,
) -> torch.Tensor:
    """Run local Q against global original and replicated compressed KV.

    Original KV prefixes and compressed indices are relative to each sample
    in the kernel. The caller retains ownership of sequence collectives.
    """
    sp_size = original.size(1) // q.size(1)
    shard = metadata.query_shard(sp_size, sp_rank)
    if original.shape[:2] != metadata.segment_ids.shape or q.shape[:2] != shard.segment_ids.shape:
        raise ValueError("TND Q and original KV must match the local and global packed widths.")
    has_compressed = compressed is not None and indices is not None and indices.size(-1) > 0
    if has_compressed:
        if ratio not in (1, 2, 4):
            raise ValueError("CANN compressed MLA requires compression ratio 1, 2, or 4.")
        metadata.check_compressed_indices(shard, indices, ratio)
        compressed_cu = metadata.compressed_kv(ratio)[0].tolist()
        if compressed.size(1) != compressed_cu[-1]:
            raise ValueError("Compressed KV must match the global complete-block layout.")
    # Preserve gradient participation even when the local shard has no query
    # or a batch has no visible compressed blocks.
    output = q * 0 + original.reshape(-1)[:0].sum() + sinks[:0].sum()
    if compressed is not None:
        output = output + compressed.reshape(-1)[:0].sum()

    groups: dict[int, list[_AttentionPart]] = defaultdict(list)
    irregular_parts: list[tuple[int, list[_AttentionPart]]] = []
    start = shard.token_slice.start
    cu = metadata.cu_seqlens.tolist()
    for sample, (begin, end) in enumerate(zip(cu[:-1], cu[1:], strict=True)):
        left = max(begin, start) - start
        right = min(end, shard.token_slice.stop) - start
        if left >= right:
            continue
        if not has_compressed:
            groups[0].append(_AttentionPart(
                q[0, left:right], original[0, begin : start + right].unsqueeze(1),
                None, None, 0, slice(left, right),
            ))
            continue

        block_start, block_end = compressed_cu[sample : sample + 2]
        # Pack irregular selections into groups with the same number of
        # selected blocks. Keep the normal causal-prefix progression fused.
        selected = indices[0, left:right]
        valid = selected >= 0
        counts = valid.sum(-1)
        relative = torch.where(valid, selected - block_start, block_end - block_start)
        relative = relative.to(torch.int32).sort(dim=-1).values
        visible = ((shard.position_ids[0, left:right] + 1) // ratio).clamp_max(selected.size(-1))
        chunks = [(0, right - left, selected.size(-1))]
        irregular = not torch.equal(counts, visible)
        if int(visible[-1]) == 0:
            chunks = [(0, right - left, 0)]
        elif irregular:
            count_list = counts.tolist()
            chunks = []
            chunk_start = 0
            for stop in range(1, len(count_list) + 1):
                if stop == len(count_list) or count_list[stop] != count_list[chunk_start]:
                    chunks.append((chunk_start, stop, count_list[chunk_start]))
                    chunk_start = stop

        for chunk_start, stop, topk in chunks:
            chunk_left = left + chunk_start
            chunk_right = left + stop
            prefix = start + chunk_right - begin
            blocks = compressed[0, block_start : block_start + prefix // ratio].unsqueeze(1) if topk else None
            picks = relative[chunk_start:stop, :topk].unsqueeze(1) if topk else None
            if picks is not None:
                picks = picks.masked_fill(picks >= block_end - block_start, -1)
            part = _AttentionPart(
                q[0, chunk_left:chunk_right], original[0, begin : start + chunk_right].unsqueeze(1),
                blocks, picks, prefix % ratio if topk else 0, slice(chunk_left, chunk_right),
            )
            if irregular:
                # Prefixes of one sample overlap. Keep a view per call so
                # varying top-k does not copy O(tokens**2) KV into autograd.
                irregular_parts.append((topk, [part]))
            else:
                groups[topk].append(part)

    outputs, positions = [], []
    for topk, parts in [*groups.items(), *irregular_parts]:
        queries = [part.query for part in parts]
        originals = [part.original for part in parts]
        blocks = [part.compressed for part in parts] if topk else []
        result = ops.sparse_flash_mla(
            _pack(queries), _pack(originals), _pack(blocks) if topk else None,
            _pack([part.indices for part in parts]) if topk else None,
            q.new_tensor([part.residual for part in parts], dtype=torch.int32) if topk else None,
            sinks.contiguous(), scale, ratio if topk else 1, 127, 0,
            cu_seq_lens_q=_cumulative(queries),
            cu_seq_lens_ori_kv=_cumulative(originals),
            cu_seq_lens_cmp_kv=_cumulative(blocks) if topk else None,
            impl="npu_sparse_flash_mla",
        )
        positions.extend(
            torch.arange(part.query_slice.start, part.query_slice.stop, device=q.device)
            for part in parts
        )
        outputs.append(_ContiguousAttentionGradient.apply(result))
    if outputs:
        output = output.index_copy(1, _pack(positions), _pack(outputs).unsqueeze(0))
    return output


# Lightning Indexer

def _load_indexer_ops() -> ModuleType:
    import cann_ops_transformer

    return cann_ops_transformer


def check_indexer_kernels(config: DeepseekV41TextConfig) -> None:
    if config.candidate_source_layer_id >= 0:
        blocks = config.candidate_topk_blocks
        if not 0 < blocks <= 2048 or blocks % 64:
            raise ValueError("Fused Indexer candidate_topk_blocks must be a multiple of 64 in [64, 2048].")
    master = _load_indexer_ops()
    vendor = getattr(master, "lightning_indexer_v2", None)
    entry = getattr(vendor, "lightning_indexer", None)
    if not callable(entry) or "candidate_topk_blocks" not in signature(entry).parameters:
        raise RuntimeError("DeepSeek V4.1 requires the vendor lightning_indexer_v2 wrapper.")
    if config.candidate_source_layer_id >= 0 and not callable(getattr(master, "sparse_lightning_indexer", None)):
        raise RuntimeError("DeepSeek V4.1 candidate selection requires sparse_lightning_indexer.")


def _cu(lengths: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor([0, *lengths], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)


@torch.no_grad()
def select_indexer_blocks(
    self: DeepseekV41Indexer,
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor | None,
    candidates: torch.Tensor | None,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the vendor ops on valid TND rows and map segment-local results back."""
    context = self.sequence_parallel
    local_width = q.size(1)
    span = context.span(local_width)
    geometry = metadata_from_segments(attention_mask)
    sample_bounds = geometry.cu_seqlens.tolist()
    ratio = self.compress_ratio
    block_bounds = geometry.compressed_kv(ratio)[0].tolist()
    if block_bounds[-1] == 0:
        return q.new_empty((1, local_width, 0), dtype=torch.long), None
    if index_k is None or index_k.size(1) != block_bounds[-1]:
        raise ValueError("Fused Indexer expected the global complete-block key layout.")

    q = context.gather(q)
    weights = context.gather(weights)
    token_ranges = []
    token_lengths, block_lengths, residuals = [], [], []
    offsets, visible = [], []
    for sample in range(len(block_bounds) - 1):
        block_start, block_end = block_bounds[sample:sample + 2]
        if block_start == block_end:
            continue
        left, right = sample_bounds[sample:sample + 2]
        length = right - left
        token_ranges.append(torch.arange(left, right, device=q.device))
        token_lengths.append(length)
        block_lengths.append(block_end - block_start)
        residuals.append(length % ratio)
        offsets.append(torch.full((length, 1), block_start, device=q.device, dtype=torch.int32))
        visible.append(torch.arange(1, length + 1, device=q.device).div(ratio, rounding_mode="floor")[:, None])

    tokens = torch.cat(token_ranges)
    query = q[0].index_select(0, tokens).to(torch.bfloat16).contiguous()
    key = index_k[0].unsqueeze(1).to(torch.bfloat16).contiguous()
    weight = weights[0].index_select(0, tokens).float().contiguous()
    kwargs = {
        "cu_seqlens_q": _cu(token_lengths, q.device),
        "cu_seqlens_k": _cu(block_lengths, q.device),
        "cmp_residual_k": None if ratio == 1 else torch.tensor(residuals, device=q.device, dtype=torch.int32),
        "max_seqlen_q": -1, "layout_q": "TND", "layout_k": "TND", "mask_mode": 3, "cmp_ratio": ratio,
    }
    master = _load_indexer_ops()
    pool = None
    if candidates is not None and not self.is_candidate_source:
        if self.candidate_source_ratio != ratio:
            raise ValueError("Fused Indexer candidate source and consumer must use the same compression ratio.")
        selected, _ = master.sparse_lightning_indexer(
            query, key, weight, self.index_topk, candidates,
            candidate_block_size=self.candidate_block_size, **kwargs,
        )
    elif self.is_candidate_source:
        selected, _, pool, _ = master.lightning_indexer_v2.lightning_indexer(
            query, key, weight, self.index_topk,
            candidate_topk_blocks=self.candidate_topk_blocks, candidate_block_size=self.candidate_block_size,
            **kwargs,
        )
        pool = pool.contiguous()
    else:
        selected, _ = master.lightning_indexer_v2.lightning_indexer(
            query, key, weight, self.index_topk, return_value=0, **kwargs,
        )
    selected = selected.squeeze(1)
    in_range = (selected >= 0) & (selected < torch.cat(visible))
    global_picks = torch.where(in_range, selected + torch.cat(offsets), -1).long()
    out = q.new_full((q.size(1), selected.size(-1)), -1, dtype=torch.long)
    out.index_copy_(0, tokens, global_picks)
    return out[None, span].clone(), pool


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


def _has_csa2_source(config: DeepseekV41TextConfig) -> bool:
    return any(
        0 <= index < len(config.compress_ratios) and config.compress_ratios[index] == 2
        for index in config.kv_source_layer_ids
    )


def select_compressor(hidden_size: int) -> Callable[..., torch.Tensor] | None:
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


def check_indexer_kl_config(
    config: "DeepseekV41TextConfig", enabled: Collection[str],
) -> None:
    if not {"sparse_attention", "lightning_indexer"}.issubset(enabled):
        raise ValueError("Indexer KL requires the fused sparse attention and Lightning Indexer path.")
    if config.index_head_dim != 128 or config.index_topk not in (512, 1024, 2048, 4096, 8192):
        raise ValueError("CANN Indexer KL requires index_head_dim=128 and top-k in {512,1024,2048,4096,8192}.")
    ratios = config.compress_ratios
    index_layers = set(config.index_source_layer_ids)
    if not index_layers or any(not 0 <= layer < len(ratios) for layer in index_layers):
        raise ValueError("Indexer KL requires valid compressed index source layers.")
    key_ratio = 0
    for layer, ratio in enumerate(ratios):
        if layer in config.kv_source_layer_ids:
            key_ratio = ratio if layer in index_layers else 0
        if layer in index_layers and (ratio <= 0 or ratio != key_ratio):
            raise ValueError(f"Indexer KL layer {layer} requires an Indexer key source with ratio {ratio}.")


def load_indexer_kl_kernels() -> ModuleType:
    import cann_ops_transformer as vendor

    if not all(callable(getattr(vendor, name, None)) for name in (
        "sparse_lightning_indexer_kl_loss_grad_metadata",
        "sparse_lightning_indexer_kl_loss_grad",
    )):
        raise RuntimeError("DeepSeek V4.1 requires the CANN Indexer KL grad and metadata kernels.")
    return vendor


class _IndexerKLSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, weights, selected, target, options, max_query, max_key):
        kernels = load_indexer_kl_kernels()
        # The kernel reads the valid prefix. Keep the target paired with its
        # selected slot while moving invalid slots to the end.
        slots = torch.arange(selected.size(-1), device=selected.device, dtype=torch.float32)
        permutation = (slots + (selected < 0) * selected.size(-1)).argsort(dim=-1)
        indices = selected.gather(-1, permutation).contiguous()
        target = target.gather(-1, permutation).float().contiguous()
        metadata = kernels.sparse_lightning_indexer_kl_loss_grad_metadata(
            query.size(1), key.size(1), query.size(-1),
            batch_size=options["cu_seqlens_q"].numel() - 1,
            max_seqlen_q=max_query, max_seqlen_k=max_key, topk=indices.size(-1), **options,
        )
        dq, dk, dw, distribution = kernels.sparse_lightning_indexer_kl_loss_grad(
            query.contiguous(), key.contiguous(), weights.contiguous(),
            indices, target, metadata=metadata, **options,
        )
        ctx.save_for_backward(dq, dk, dw)
        predicted = torch.where(target > 0, distribution.float(), 1.0).clamp_min(1e-30)
        return (torch.xlogy(target, target) - target * predicted.log()).sum()

    @staticmethod
    def backward(ctx, grad_output):
        dq, dk, dw = ctx.saved_tensors
        return dq * grad_output, dk * grad_output, dw * grad_output, None, None, None, None, None


def indexer_kl_sum(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    selected: torch.Tensor,
    target: torch.Tensor,
    *,
    query_cu: torch.Tensor,
    key_cu: torch.Tensor,
    key_residual: torch.Tensor | None,
    ratio: int,
    max_query: int,
    max_key: int,
) -> torch.Tensor:
    """Return the KL numerator and keep the target outside the gradient graph."""
    options = {
        "cu_seqlens_q": query_cu, "cu_seqlens_k": key_cu,
        "cmp_residual_k": key_residual, "layout_q": "TND", "layout_k": "TND",
        "mask_mode": 3, "cmp_ratio": ratio,
    }
    return _IndexerKLSum.apply(
        query, key, weights, selected, target.detach(), options, max_query, max_key,
    )


def packed_indexer_kl_sum(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    selected: torch.Tensor,
    targets: torch.Tensor,
    supervised: torch.Tensor,
    metadata: PackedAttentionMetadata,
    *,
    ratio: int,
    sp_rank: int,
) -> torch.Tensor:
    """Pack only local queries, with each sample's prefix of replicated keys."""
    sp_size = metadata.segment_ids.size(1) // query.size(1)
    shard = metadata.query_shard(sp_size, sp_rank)
    metadata.check_compressed_indices(shard, selected, ratio)
    sample_bounds = metadata.cu_seqlens.tolist()
    block_bounds = metadata.compressed_kv(ratio)[0].tolist()
    start = shard.token_slice.start
    queries, keys, weight_parts, slots, probabilities, residuals = [], [], [], [], [], []
    for sample, (begin, end) in enumerate(zip(sample_bounds[:-1], sample_bounds[1:], strict=True)):
        left = max(begin, start) - start
        right = min(end, shard.token_slice.stop) - start
        if left >= right:
            continue
        prefix = start + right - begin
        count, residual = divmod(prefix, ratio)
        if count == 0:
            continue
        block_start = block_bounds[sample]
        segment_slots = selected[0, left:right]
        queries.append(query[0, left:right])
        keys.append(key[0, block_start:block_start + count].unsqueeze(1))
        weight_parts.append(weights[0, left:right])
        slots.append(torch.where(segment_slots >= 0, segment_slots - block_start, -1).int().unsqueeze(1))
        probabilities.append((targets[0, left:right] * supervised[0, left:right, None]).unsqueeze(1))
        residuals.append(residual)
    if not queries:
        return query.reshape(-1)[:0].float().sum() + key.reshape(-1)[:0].sum() + weights.reshape(-1)[:0].sum()
    lengths_q = [item.size(0) for item in queries]
    lengths_k = [item.size(0) for item in keys]
    query_cu = query.new_tensor([0, *lengths_q], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    key_cu = query.new_tensor([0, *lengths_k], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return indexer_kl_sum(
        torch.cat(queries).to(torch.bfloat16), torch.cat(keys).to(torch.bfloat16), torch.cat(weight_parts).float(),
        torch.cat(slots), torch.cat(probabilities), query_cu=query_cu, key_cu=key_cu,
        key_residual=query.new_tensor(residuals, dtype=torch.int32) if ratio > 1 else None,
        ratio=ratio, max_query=max(lengths_q), max_key=max(lengths_k),
    )


def install_sequence_parallel(model: nn.Module, settings: dict[str, Any], plan: NpuFusionPlan) -> None:
    """Install shared read-only SP context after the collective groups exist."""
    context = SequenceParallelContext(
        group=settings["sp_group"], size=settings["sp_size"], rank=settings["sp_rank"],
    )
    if context.size > 1 and context.group is None:
        raise ValueError("DeepSeek V4.1 sequence parallelism requires a process group.")
    model.sequence_parallel = context
    use_fused_indexer = "lightning_indexer" in plan.enabled
    fused_compressor = plan.compressor

    for layer in model.layers:
        layer.sequence_parallel = context
        layer.attn.sequence_parallel = context
        layer.attn.pre_attention_ops.sequence_parallel = context
        if fused_compressor is not None and layer.is_kv_source and layer.attn.compress_ratio == 2:
            compressor = layer.attn.compressor
            compressor.forward = MethodType(fused_compressor, compressor)
        if layer.attn.indexer is not None:
            indexer = layer.attn.indexer
            indexer.sequence_parallel = context
            if use_fused_indexer:
                indexer._select_blocks = MethodType(select_indexer_blocks, indexer)
