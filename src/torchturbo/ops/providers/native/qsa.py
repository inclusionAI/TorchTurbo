"""PyTorch tensor implementations for packed QSA."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ...base import OpImpl, OpImplKind
from ...qsa import blocks_to_token_ids, selected_token_attention
from ...registry import register_op

_INDEXER_CHUNK_SIZE = 256


@register_op(
    op_name="qsa_indexer_blocks",
    impl_name="torch_qsa_indexer_blocks",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchQsaIndexerBlocks(OpImpl):
    def __call__(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        *,
        query_start: int,
        block_size: int,
        topk: int,
    ) -> torch.Tensor:
        """Select visible complete blocks for [tokens, heads, width] queries.

        Keys are the caller's [blocks, width] compressed keys for one sample.
        Return sample-local int32 block IDs, followed by -1 for unused slots.
        """
        selected = torch.full((query.shape[0], topk), -1, device=query.device, dtype=torch.int32)
        for first in range(0, query.shape[0], _INDEXER_CHUNK_SIZE):
            last = min(first + _INDEXER_CHUNK_SIZE, query.shape[0])
            num_blocks = min((query_start + last) // block_size, keys.shape[0])
            if num_blocks == 0:
                continue
            complete = (torch.arange(first, last, device=query.device) + query_start + 1) // block_size
            scores = query[first:last].float() @ keys[:num_blocks].float().transpose(0, 1)
            scores = scores.relu().sum(1) / math.sqrt(query.shape[-1])
            visible = torch.arange(num_blocks, device=query.device) < complete[:, None]
            scores.masked_fill_(~visible, torch.finfo(scores.dtype).min)
            count = min(topk, num_blocks)
            block_ids = scores.topk(count, dim=-1).indices
            selected[first:last, :count] = block_ids.masked_fill(block_ids >= complete[:, None], -1)
        return selected


def _torch_selected_rows(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    dropout: float,
    softmax_scale: float | None,
    target_dtype: torch.dtype | None,
) -> torch.Tensor:
    if query.dtype == torch.float32 and target_dtype is not None:
        query, key, value = (tensor.to(target_dtype) for tensor in (query, key, value))
    batch_offsets = torch.arange(key.shape[0], device=key.device).view(-1, 1, 1) * key.shape[1]
    indices = (token_ids.clamp_min(0) + batch_offsets).flatten().long()
    width = token_ids.shape[-1]
    key = key.flatten(0, 1).index_select(0, indices).unflatten(0, (-1, width)).transpose(1, 2)
    value = value.flatten(0, 1).index_select(0, indices).unflatten(0, (-1, width)).transpose(1, 2)
    query_rows = query.flatten(0, 1).unsqueeze(2)
    mask = (token_ids >= 0).reshape(-1, 1, 1, width)
    visible = mask.any(-1, keepdim=True)
    # Some SDPA backends need a visible row even for padding-only queries.
    mask[..., :1] |= ~visible
    output = F.scaled_dot_product_attention(
        query_rows, key, value, attn_mask=mask, dropout_p=dropout,
        scale=softmax_scale, enable_gqa=query_rows.shape[1] != key.shape[1],
    )
    return output.masked_fill(~visible, 0).squeeze(2).unflatten(0, query.shape[:2])


@register_op(
    op_name="qsa_attention",
    impl_name="torch_qsa_attention",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchQsaAttention(OpImpl):
    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_ids: torch.Tensor,
        cu_seq_lens: torch.Tensor,
        *,
        query_offset: int,
        block_size: int,
        dropout: float = 0.0,
        softmax_scale: float | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Attend to selected blocks and the causal tail in BSND layout."""
        token_ids = blocks_to_token_ids(
            block_ids, cu_seq_lens, query_offset=query_offset, block_size=block_size,
        )
        return selected_token_attention(
            query, key, value, token_ids, dropout=dropout,
            softmax_scale=softmax_scale, target_dtype=target_dtype,
            run_chunk=_torch_selected_rows,
        )
