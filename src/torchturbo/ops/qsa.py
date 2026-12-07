"""Tensor utilities for packed sparse attention providers."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import torch
from torch.utils.checkpoint import checkpoint

_INDEXER_CHUNK_SIZE = 256
_QSA_ATTENTION_MAX_KV_BYTES = 1 << 30


def blocks_to_token_ids(
    block_ids: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    *,
    query_offset: int,
    block_size: int,
) -> torch.Tensor:
    """Expand complete blocks and append each query's causal tail."""
    batch, length, budget = block_ids.shape
    block_width = budget * block_size
    token_ids = block_ids.new_full((batch, length, block_width + block_size - 1), -1)
    offsets = torch.arange(block_size, device=block_ids.device, dtype=block_ids.dtype)
    for start, stop in itertools.pairwise(cu_seq_lens.tolist()):
        first = max(start - query_offset, 0)
        last = min(stop - query_offset, length)
        for first_row in range(first, last, _INDEXER_CHUNK_SIZE):
            last_row = min(first_row + _INDEXER_CHUNK_SIZE, last)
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


def selected_token_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    qsa_token_ids: torch.Tensor,
    *,
    run_chunk: Callable,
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
                run_chunk,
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
            output = run_chunk(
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
