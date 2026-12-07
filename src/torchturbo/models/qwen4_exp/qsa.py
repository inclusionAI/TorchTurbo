"""Packed QSA with local queries and sequence-parallel key/value gathering."""

from __future__ import annotations

import itertools
from typing import Any

import torch
from torch.distributed import ProcessGroup
from transformers.integrations.flash_attention import get_target_dtype

from torchturbo.ops import get_ops_or_none
from torchturbo.ops.providers.native.qsa import TorchQsaIndexerBlocks
from torchturbo.ops.qsa import (
    blocks_to_token_ids,
    selected_token_attention as qsa_attention_forward,
)

from ..modules.attention.ulysses import all_gather_sp_with_grad_reduce
from ..modules.comm.comm import gather_from_sequence_parallel_region
from .modeling_qwen4_exp import (
    Qwen4ExpTextAttention,
    Qwen4ExpTextQSAIndexer,
    apply_rotary_pos_emb,
)


def qsa_indexer_forward(
    indexer: Qwen4ExpTextQSAIndexer,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    cu_seq_lens: torch.Tensor,
    *,
    sp_group: ProcessGroup | None = None,
    sp_size: int = 1,
    sp_rank: int = 0,
    return_blocks: bool = False,
) -> torch.Tensor:
    """Select global token indices for each local packed query.

    Queries retain all indexer heads on their owning rank. Only raw keys and
    their rotary positions are gathered. Blocks start at each packed sample's
    boundary; selection includes complete top-k blocks and the causal tail.

    Returns:
        Sample-local block IDs when return_blocks is True, or global token
        IDs including the causal tail otherwise. Unused slots contain -1.
    """
    batch_size, local_length, _ = hidden_states.shape
    if batch_size != 1:
        raise ValueError("Packed QSA expects a single flattened batch row.")

    head_dim = indexer.index_head_dim
    cos, sin = position_embeddings
    # Do not cache a no-grad input cast that Q/K/V would reuse without gradients.
    query, raw_keys = indexer.index_qk_proj(hidden_states.detach()).split(
        (indexer.index_n_heads * head_dim, head_dim), dim=-1
    )
    query = indexer.q_layernorm(query.unflatten(-1, (indexer.index_n_heads, head_dim)))
    query = apply_rotary_pos_emb(query, cos=cos, sin=sin, unsqueeze_dim=2)

    if sp_size > 1:
        raw_key_dtype = raw_keys.dtype
        widths = (head_dim, cos.shape[-1], sin.shape[-1])
        selection_state = torch.cat((raw_keys, cos, sin), dim=-1)
        selection_state = gather_from_sequence_parallel_region(
            selection_state.movedim(1, 0).contiguous(),
            tensor_parallel_output_grad=False,
            group=sp_group,
        ).movedim(0, 1)
        raw_keys, cos, sin = selection_state.split(widths, dim=-1)
        # RoPE can stay FP32 under autocast; pooling must round to the key dtype.
        raw_keys = raw_keys.to(raw_key_dtype)

    ratio = indexer.compress_ratio
    block_ids = torch.full(
        (1, local_length, indexer.block_topk), -1,
        dtype=torch.int32, device=hidden_states.device,
    )
    query_offset = sp_rank * local_length
    token_positions = torch.arange(raw_keys.shape[1], device=hidden_states.device)
    dispatcher = get_ops_or_none()
    select_blocks = (
        TorchQsaIndexerBlocks() if dispatcher is None else dispatcher.qsa_indexer_blocks
    )

    for segment_start, segment_stop in itertools.pairwise(cu_seq_lens.tolist()):
        query_start = max(segment_start, query_offset)
        query_stop = min(segment_stop, query_offset + local_length)
        if query_start >= query_stop:
            continue

        # Later blocks cannot be visible to any query owned by this rank.
        num_blocks = (query_stop - segment_start) // ratio
        if num_blocks:
            block_stop = segment_start + num_blocks * ratio
            pooled_keys = raw_keys[:, segment_start:block_stop].unflatten(
                1, (num_blocks, ratio)
            )
            pooled_keys = indexer.k_layernorm(
                pooled_keys.float().mean(dim=2).to(raw_keys.dtype)
            )
            block_starts = token_positions[segment_start:block_stop:ratio]
            block_keys = apply_rotary_pos_emb(
                pooled_keys.unsqueeze(2),
                cos=cos.index_select(1, block_starts),
                sin=sin.index_select(1, block_starts),
                unsqueeze_dim=2,
            )[0, :, 0]

            local_start = query_start - query_offset
            local_stop = query_stop - query_offset
            block_ids[0, local_start:local_stop] = select_blocks(
                query[0, local_start:local_stop], block_keys,
                query_start=query_start - segment_start,
                block_size=ratio,
                topk=indexer.block_topk,
            )

    if return_blocks:
        return block_ids
    return blocks_to_token_ids(
        block_ids, cu_seq_lens, query_offset=query_offset, block_size=ratio,
    )


def qsa_forward(
    self: Qwen4ExpTextAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values: Any = None,
    *,
    sp_group: ProcessGroup | None = None,
    sp_size: int = 1,
    sp_rank: int = 0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Keep Q local and gather K/V for packed sequence-parallel QSA."""
    cu_seq_lens = kwargs.get("cu_seq_lens_q")
    if past_key_values is not None or cu_seq_lens is None:
        return Qwen4ExpTextAttention.forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values,
            **kwargs,
        )

    block_ids = qsa_indexer_forward(
        self.indexer,
        hidden_states,
        position_embeddings,
        cu_seq_lens,
        sp_group=sp_group,
        sp_size=sp_size,
        sp_rank=sp_rank,
        return_blocks=True,
    )
    input_shape = hidden_states.shape[:-1]
    head_shape = (*input_shape, -1, self.head_dim)
    query, gate = (
        self.q_proj(hidden_states)
        .view(*input_shape, -1, self.head_dim * 2)
        .chunk(2, dim=-1)
    )
    query = self.q_norm(query.reshape(head_shape))
    key = self.k_norm(self.k_proj(hidden_states).view(head_shape))
    value = self.v_proj(hidden_states).view(head_shape)
    cos, sin = position_embeddings
    query, key = apply_rotary_pos_emb(query, key, cos, sin, unsqueeze_dim=2)
    # One collective also keeps backward ordering identical on padding-only ranks.
    key_value = all_gather_sp_with_grad_reduce(
        torch.cat((key, value), dim=-1), 1, sp_group, sp_size
    )
    key, value = key_value.chunk(2, dim=-1)

    query_offset = sp_rank * hidden_states.shape[1]
    block_size = self.indexer.compress_ratio
    dropout = self.attention_dropout if self.training else 0.0
    target_dtype = get_target_dtype(query, self)
    dispatcher = get_ops_or_none()
    if dispatcher is None:
        token_ids = blocks_to_token_ids(
            block_ids, cu_seq_lens, query_offset=query_offset, block_size=block_size,
        )
        output = qsa_attention_forward(
            query, key, value, token_ids, dropout=dropout,
            softmax_scale=self.scaling, target_dtype=target_dtype,
        )
    else:
        output = dispatcher.qsa_attention(
            query, key, value, block_ids, cu_seq_lens,
            query_offset=query_offset, block_size=block_size, dropout=dropout,
            softmax_scale=self.scaling, target_dtype=target_dtype,
        )
    output = output.reshape(*input_shape, -1)
    output = output * torch.sigmoid(gate.reshape(*input_shape, -1))
    return self.o_proj(output), None
