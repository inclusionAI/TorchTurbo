"""Tensor utilities for packed sparse attention providers."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import torch
from torch.utils.checkpoint import checkpoint

from .base import OpImpl

# Selected KV rows are transient. Bound the peak of each recomputed chunk.
_QSA_ATTENTION_MAX_KV_BYTES = 1 << 30


def flash_attention_forward(*args, **kwargs) -> torch.Tensor:
    # Selected rows already fill every position in their varlen tensors.
    from transformers.modeling_flash_attention_utils import _flash_attention_forward

    return _flash_attention_forward(*args, **kwargs)


def blocks_to_token_ids(
    block_ids: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    *,
    query_offset: int,
    block_size: int,
) -> torch.Tensor:
    """Expand sample-local complete blocks and append each query's causal tail."""
    batch, length, budget = block_ids.shape
    token_ids = block_ids.new_full((batch, length, budget * block_size + block_size - 1), -1)
    offsets = torch.arange(block_size, device=block_ids.device, dtype=block_ids.dtype)
    tail_offsets = offsets[:-1]
    for start, stop in itertools.pairwise(cu_seq_lens.tolist()):
        first = max(start - query_offset, 0)
        last = min(stop - query_offset, length)
        if first >= last:
            continue
        blocks = block_ids[:, first:last]
        valid = blocks >= 0
        ids = token_ids[:, first:last]
        tokens = blocks[..., None] * block_size + start + offsets
        ids[..., :budget * block_size] = tokens.masked_fill(~valid[..., None], -1).flatten(-2)
        positions = torch.arange(first, last, device=blocks.device, dtype=blocks.dtype)
        positions = positions + query_offset - start
        tail_start = ((positions + 1) // block_size) * block_size
        tail = tail_start[:, None] + tail_offsets
        tail_ids = (tail + start).masked_fill(tail > positions[:, None], -1)
        destinations = valid.sum(-1)[..., None] * block_size + tail_offsets
        ids.scatter_(-1, destinations, tail_ids.expand_as(destinations))
    return token_ids


def _flash_selected_rows(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    dropout: float,
    softmax_scale: float | None,
    target_dtype: torch.dtype | None,
) -> torch.Tensor:
    """Pack each query and its selected KV rows into one varlen sequence."""
    batch_size, query_length = query.shape[:2]
    valid_tokens = token_ids >= 0
    lengths = valid_tokens.sum(dim=-1).flatten()
    query_indices = torch.nonzero(lengths, as_tuple=False).flatten()
    # Match HF's FP32 correction even when this chunk has no valid queries.
    output_dtype = query.dtype
    if query.dtype == torch.float32 and target_dtype is not None:
        output_dtype = target_dtype
    output = query.new_zeros(
        batch_size * query_length, query.shape[2], value.shape[-1], dtype=output_dtype
    )
    if query_indices.numel() == 0:
        # Padding-only ranks must still join the K/V backward collective.
        zero = query[:, :0].sum() + key[:, :0].sum() + value[:, :0].sum()
        return output.view(batch_size, query_length, *output.shape[1:]) + zero.to(
            output_dtype
        )

    batch_offsets = (
        torch.arange(batch_size, device=token_ids.device) * key.shape[1]
    ).view(batch_size, 1, 1)
    key_indices = (token_ids + batch_offsets)[valid_tokens].long()
    selected_query = query.flatten(0, 1).index_select(0, query_indices)
    selected_key = key.flatten(0, 1).index_select(0, key_indices)
    selected_value = value.flatten(0, 1).index_select(0, key_indices)
    lengths = lengths.index_select(0, query_indices).to(torch.int32)
    num_queries = query_indices.numel()
    num_kv_heads = key.shape[2]
    heads_per_kv = query.shape[2] // num_kv_heads
    # Queries sharing one KV head are independent softmax rows. Folding those
    # heads into the query sequence preserves every score and KV derivative.
    selected_query = selected_query.unflatten(1, (num_kv_heads, heads_per_kv))
    selected_query = selected_query.transpose(1, 2).flatten(0, 1)
    cu_query = torch.arange(
        0, (num_queries + 1) * heads_per_kv, heads_per_kv,
        dtype=torch.int32, device=query.device,
    )
    cu_key = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))

    selected_output = flash_attention_forward(
        selected_query.unsqueeze(0),
        selected_key.unsqueeze(0),
        selected_value.unsqueeze(0),
        None,
        selected_query.shape[0],
        False,
        dropout=dropout,
        softmax_scale=softmax_scale,
        target_dtype=target_dtype,
        cu_seq_lens_q=cu_query,
        cu_seq_lens_k=cu_key,
        max_length_q=heads_per_kv,
        max_length_k=token_ids.shape[-1],
        attn_implementation="flash_attention_2",
    )
    selected_output = selected_output.reshape(
        num_queries, heads_per_kv, num_kv_heads, value.shape[-1]
    ).transpose(1, 2).flatten(1, 2)
    output = output.index_copy(0, query_indices, selected_output)
    return output.view(batch_size, query_length, *output.shape[1:])


def selected_token_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    qsa_token_ids: torch.Tensor,
    *,
    dropout: float = 0.0,
    softmax_scale: float | None = None,
    target_dtype: torch.dtype | None = None,
    run_chunk: Callable = _flash_selected_rows,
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



class FlashQsaAttention(OpImpl):
    """Use device FlashAttention for the selected KV rows."""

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
        token_ids = blocks_to_token_ids(
            block_ids, cu_seq_lens, query_offset=query_offset, block_size=block_size,
        )
        return selected_token_attention(
            query, key, value, token_ids, dropout=dropout,
            softmax_scale=softmax_scale, target_dtype=target_dtype,
        )
