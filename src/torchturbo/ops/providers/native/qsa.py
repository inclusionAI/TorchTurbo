"""PyTorch tensor implementations for packed QSA."""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ...base import OpImpl, OpImplKind
from ...registry import register_op

_INDEXER_CHUNK_SIZE = 256
_BLOCK_EXPANSION_CHUNK_SIZE = 256
_QSA_ATTENTION_MAX_KV_BYTES = 1 << 30


@register_op(
    op_name="qsa_indexer",
    impl_name="torch_qsa_indexer",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchQsaIndexer(OpImpl):
    def __call__(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        cu_seq_lens: torch.Tensor,
        *,
        query_offset: int,
        block_size: int,
        topk: int,
    ) -> torch.Tensor:
        """Select global KV rows for local [tokens, heads, width] queries.

        Compressed keys concatenate the complete blocks of each sample. The
        output is [1, tokens, topk * block_size + block_size - 1]. Complete
        blocks occupy the first slots, followed by the causal tail and padding.
        """
        boundaries = cu_seq_lens.tolist()
        block_ids = query.new_full((1, query.shape[0], topk), -1, dtype=torch.int32)
        key_offset = 0
        for start, stop in itertools.pairwise(boundaries):
            num_blocks = (stop - start) // block_size
            sample_keys = keys[key_offset : key_offset + num_blocks]
            key_offset += num_blocks
            first = max(start - query_offset, 0)
            last = min(stop - query_offset, query.shape[0])
            for left in range(first, last, _INDEXER_CHUNK_SIZE):
                right = min(left + _INDEXER_CHUNK_SIZE, last)
                visible = min((query_offset + right - start) // block_size, num_blocks)
                if visible == 0:
                    continue
                positions = torch.arange(left, right, device=query.device) + query_offset - start
                complete = (positions + 1) // block_size
                scores = query[left:right].float() @ sample_keys[:visible].float().transpose(0, 1)
                scores = scores.relu().sum(1) / math.sqrt(query.shape[-1])
                mask = torch.arange(visible, device=query.device) < complete[:, None]
                scores.masked_fill_(~mask, torch.finfo(scores.dtype).min)
                count = min(topk, visible)
                ids = scores.topk(count, dim=-1).indices
                block_ids[0, left:right, :count] = ids.masked_fill(ids >= complete[:, None], -1)
        return self._blocks_to_token_ids(
            block_ids, boundaries, query_offset=query_offset, block_size=block_size,
        )

    @staticmethod
    def _blocks_to_token_ids(
        block_ids: torch.Tensor,
        boundaries: list[int],
        *,
        query_offset: int,
        block_size: int,
    ) -> torch.Tensor:
        """Expand complete blocks and append each query's causal tail."""
        batch, length, budget = block_ids.shape
        block_width = budget * block_size
        token_ids = block_ids.new_full((batch, length, block_width + block_size - 1), -1)
        offsets = torch.arange(block_size, device=block_ids.device, dtype=block_ids.dtype)
        for start, stop in itertools.pairwise(boundaries):
            first = max(start - query_offset, 0)
            last = min(stop - query_offset, length)
            for first_row in range(first, last, _BLOCK_EXPANSION_CHUNK_SIZE):
                last_row = min(first_row + _BLOCK_EXPANSION_CHUNK_SIZE, last)
                blocks = block_ids[:, first_row:last_row]
                ids = token_ids[:, first_row:last_row]
                tokens = blocks[..., None] * block_size + start + offsets
                tokens.masked_fill_(blocks[..., None] < 0, -1)
                ids[..., :block_width] = tokens.flatten(-2)

                positions = torch.arange(first_row, last_row, device=blocks.device, dtype=blocks.dtype)
                positions = positions + query_offset - start
                tail_start = ((positions + 1) // block_size) * block_size
                tail = tail_start[:, None] + offsets[:-1]
                # Reserve tail slots after the full block budget, even if a block
                # provider leaves gaps in its selection.
                ids[..., block_width:] = (tail + start).masked_fill(tail > positions[:, None], -1)
        return token_ids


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
        token_ids: torch.Tensor,
        cu_seq_lens: torch.Tensor,
        *,
        query_offset: int,
        block_size: int,
        dropout: float = 0.0,
        softmax_scale: float | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Attend to the global KV rows selected by the packed indexer.

        Sequence metadata is available for providers using sample-local layouts.
        """
        return self._attend_tokens(
            query, key, value, token_ids, dropout=dropout,
            softmax_scale=softmax_scale, target_dtype=target_dtype,
        )

    def _attend_tokens(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        qsa_token_ids: torch.Tensor,
        *,
        dropout: float = 0.0,
        softmax_scale: float | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Run local queries against selected global KV rows in BSND layout.

        Selection already enforces causality and sample boundaries. Each query
        and its selected KV rows form an independent varlen sequence. Selected-row
        chunks are checkpointed to bound expanded KV activations.
        """
        key_bytes = key_states.shape[2] * key_states.shape[3] * key_states.element_size()
        value_bytes = (
            value_states.shape[2] * value_states.shape[3] * value_states.element_size()
        )
        tokens_per_query = query_states.shape[0] * qsa_token_ids.shape[-1]
        bytes_per_query = tokens_per_query * (key_bytes + value_bytes)
        chunk_size = max(1, _QSA_ATTENTION_MAX_KV_BYTES // bytes_per_query)
        needs_grad = torch.is_grad_enabled() and any(
            tensor.requires_grad for tensor in (query_states, key_states, value_states)
        )
        outputs = []
        for start in range(0, query_states.shape[1], chunk_size):
            query = query_states[:, start : start + chunk_size]
            token_ids = qsa_token_ids[:, start : start + chunk_size]
            if needs_grad:
                output = checkpoint(
                    self._attention_chunk,
                    query,
                    key_states,
                    value_states,
                    token_ids,
                    use_reentrant=False,
                    dropout=dropout,
                    softmax_scale=softmax_scale,
                    target_dtype=target_dtype,
                )
            else:
                output = self._attention_chunk(
                    query,
                    key_states,
                    value_states,
                    token_ids,
                    dropout=dropout,
                    softmax_scale=softmax_scale,
                    target_dtype=target_dtype,
                )
            outputs.append(output)
        return torch.cat(outputs, dim=1)

    def _attention_chunk(
        self,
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
