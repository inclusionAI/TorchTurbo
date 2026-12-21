"""Packed QSA with CANN GBSA forward and GBSAG backward."""

from __future__ import annotations

from functools import lru_cache
import itertools
from typing import Any, Callable

import torch
from torch.autograd.function import once_differentiable

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op

@lru_cache(maxsize=1)
def _load_gbsa_ops() -> tuple[Callable, Callable, Callable]:
    """Load the CANN metadata, forward, and backward operators."""
    from cann_ops_transformer_qwen4_gbsa.ops.attention.generic_block_sparse_attention import (
        generic_block_sparse_attention,
        generic_block_sparse_attention_metadata,
    )
    from cann_ops_transformer_qwen4_gbsag.ops.attention.generic_block_sparse_attention_grad import (
        generic_block_sparse_attention_grad,
    )

    return (
        generic_block_sparse_attention_metadata,
        generic_block_sparse_attention,
        generic_block_sparse_attention_grad,
    )


def _selected_blocks(
    token_ids: torch.Tensor,
    segment_start: int,
    block_size: int,
    kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build sorted sample-local block IDs. GBSA handles the causal tail separately."""
    budget = token_ids.shape[-1] - block_size + 1
    grouped = token_ids[:, :budget].unflatten(-1, (-1, block_size))
    valid = (grouped >= 0).all(dim=-1)
    blocks = (grouped[..., 0] - segment_start) // block_size
    sentinel = torch.iinfo(torch.int32).max
    blocks = blocks.masked_fill(~valid, sentinel).sort(dim=-1).values
    counts = valid.sum(dim=-1, dtype=torch.int32)
    blocks = blocks.masked_fill(blocks == sentinel, 0).to(torch.int32)
    return (
        blocks.unsqueeze(0).expand(kv_heads, -1, -1).contiguous(),
        counts.unsqueeze(0).expand(kv_heads, -1).contiguous(),
    )


class _GBSAAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
        block_size: int,
        scale: float,
    ) -> torch.Tensor:
        metadata_op, forward_op, backward_op = _load_gbsa_ops()
        q_length, kv_length = query.shape[0], key.shape[0]
        cu_query = torch.tensor([0, q_length], dtype=torch.int64, device=query.device)
        cu_key = torch.tensor([0, kv_length], dtype=torch.int64, device=query.device)
        options = dict(
            cu_seqlens_q=cu_query,
            cu_seqlens_kv=cu_key,
            layout_q="TND",
            layout_kv="TND",
            mask_mode=1,
            quant_mode=0,
            softmax_precision=0,
            residual_block_mode=1,
            is_consistent_topk=False,
            layout_sparse_pattern=4,
        )
        metadata = metadata_op(
            indices, counts, query.shape[1], key.shape[1], query.shape[2],
            [1, block_size], max_seqlen_q=q_length, max_seqlen_kv=kv_length,
            **options,
        )
        output, lse = forward_op(
            query, key, value, indices, counts, [1, block_size],
            metadata=metadata, softmax_scale=scale, return_softmax_lse=True,
            **options,
        )
        ctx.save_for_backward(
            query, key, value, output, lse, indices, counts,
            cu_query, cu_key,
        )
        ctx.block_size = block_size
        ctx.scale = scale
        ctx.backward_op = backward_op
        return output

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, dout: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        (query, key, value, output, lse, indices, counts,
         cu_query, cu_key) = ctx.saved_tensors
        # Forward uses packed NQT blocks (pattern 4). Pattern 0 backward
        # keeps the same Q-to-KV lists with an explicit singleton batch axis.
        dq, dk, dv = ctx.backward_op(
            query, key, value, dout.contiguous(), output, lse.contiguous(),
            indices.unsqueeze(0), counts.unsqueeze(0), [1, ctx.block_size],
            metadata=None,
            cu_seqlens_q=cu_query,
            cu_seqlens_kv=cu_key,
            layout_q="TND",
            layout_kv="TND",
            layout_sparse_pattern=0,
            softmax_scale=ctx.scale,
            mask_mode=1,
            softmax_precision=0,
            residual_block_mode=1,
            is_consistent_topk=False,
        )
        return dq, dk, dv, None, None, None, None


def qsa_gbsa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    token_ids: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    *,
    block_size: int,
    query_offset: int = 0,
    dropout: float = 0.0,
    softmax_scale: float | None = None,
    target_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run packed GBSA with right-aligned causality across SP ranks.

    Each KV prefix ends at the last local query. On A3, use matching FP16/BF16
    Q/K/V with head dimension 1-256 and query heads divisible by KV heads.
    Use a power-of-two block size in [1, 128] and at most 512 complete blocks
    per query, excluding the implicit causal tail.
    """
    if dropout != 0:
        raise ValueError("GBSA QSA does not support attention dropout.")
    if not (query.shape[0] == key.shape[0] == value.shape[0] == token_ids.shape[0] == 1):
        raise ValueError("GBSA QSA requires one flattened packed batch row.")
    if query.shape[-1] == 0 or key.shape[2] == 0 or block_size <= 0:
        raise ValueError("GBSA requires positive head dimension, KV head count and block size.")
    budget = token_ids.shape[-1] - block_size + 1
    if budget > 512 * block_size:
        raise ValueError("GBSA supports at most 512 complete blocks.")
    if (torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled()
            and any(t.requires_grad for t in (query, key, value))):
        raise ValueError("The GBSAG kernel does not support deterministic training.")
    if query.dtype == torch.float32 and target_dtype is not None:
        query, key, value = (tensor.to(target_dtype) for tensor in (query, key, value))
    if query.dtype not in (torch.float16, torch.bfloat16) or any(
        tensor.dtype != query.dtype for tensor in (key, value)
    ):
        raise ValueError("GBSA requires matching FP16 or BF16 Q/K/V.")
    scale = softmax_scale if softmax_scale is not None else query.shape[-1] ** -0.5
    boundaries = cu_seq_lens.tolist()
    if (not boundaries or boundaries[0] != 0 or boundaries[-1] > key.shape[1]
            or any(start > stop for start, stop in itertools.pairwise(boundaries))):
        raise ValueError("GBSA requires ordered packed boundaries within the global KV rows.")
    if query_offset < 0 or query_offset + query.shape[1] > key.shape[1]:
        raise ValueError("Local query slice must lie within the global sequence.")

    outputs = []
    active_rows = 0
    for segment_start, segment_stop in itertools.pairwise(boundaries):
        query_start = max(segment_start, query_offset)
        query_stop = min(segment_stop, query_offset + query.shape[1])
        if query_start >= query_stop:
            continue
        local_start, local_stop = query_start - query_offset, query_stop - query_offset
        indices, counts = _selected_blocks(
            token_ids[0, local_start:local_stop], segment_start, block_size, key.shape[2],
        )
        output = _GBSAAttention.apply(
            query[0, local_start:local_stop].contiguous(),
            key[0, segment_start:query_stop].contiguous(),
            value[0, segment_start:query_stop].contiguous(),
            indices, counts, block_size, scale,
        )
        outputs.append(output)
        active_rows += local_stop - local_start
    if active_rows < query.shape[1] or not outputs:
        # Empty sums keep Q/K/V gradient edges without reading non-finite padding.
        # Padding-only ranks must participate in the outer KV backward.
        zero = query[:, :0].sum() + key[:, :0].sum() + value[:, :0].sum()
        padding = zero.expand_as(query[0, active_rows:])
        outputs.append(padding)
    return torch.cat(outputs, dim=0).unsqueeze(0)


@register_op(
    op_name="qsa_attention",
    impl_name="npu_gbsa_qsa_attention",
    kind=OpImplKind.CUSTOM,
    priority=-10,
    devices=(TurboDevice.NPU,),
)
class NpuGbsaQsaAttention(OpImpl):
    def available(self) -> bool:
        try:
            _load_gbsa_ops()
        except (ImportError, OSError):
            return False
        return True

    __call__ = staticmethod(qsa_gbsa_attention)
