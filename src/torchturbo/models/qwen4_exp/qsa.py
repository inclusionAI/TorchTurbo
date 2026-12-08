"""Packed QSA with local queries and sequence-parallel key/value gathering."""

from __future__ import annotations

import itertools
import os
from typing import Any

import torch
from torch.distributed import ProcessGroup
from transformers.integrations.flash_attention import get_target_dtype

from torchturbo.ops import ops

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
) -> torch.Tensor:
    """Project and pool QSA keys, then select packed KV rows."""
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
    query = apply_rotary_pos_emb(query, cos=cos, sin=sin, unsqueeze_dim=2).to(raw_keys.dtype)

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
    boundaries = cu_seq_lens.tolist()
    starts = [
        torch.arange(start, stop - (stop - start) % ratio, ratio, device=raw_keys.device)
        for start, stop in itertools.pairwise(boundaries)
    ]
    block_starts = torch.cat(starts) if starts else query.new_empty(0, dtype=torch.long)
    block_positions = block_starts[:, None] + torch.arange(ratio, device=raw_keys.device)
    pooled = raw_keys[0].index_select(0, block_positions.flatten()).unflatten(0, (-1, ratio))
    pooled = indexer.k_layernorm(pooled.float().mean(dim=1).to(raw_keys.dtype))
    block_keys = apply_rotary_pos_emb(
        pooled[None, :, None],
        cos=cos.index_select(1, block_starts),
        sin=sin.index_select(1, block_starts),
        unsqueeze_dim=2,
    )[0, :, 0].to(raw_keys.dtype)

    with torch.no_grad():
        return ops.qsa_indexer(
            query[0], block_keys, cu_seq_lens, query_offset=sp_rank * local_length,
            block_size=ratio, topk=indexer.block_topk,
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

    token_ids = qsa_indexer_forward(
        self.indexer,
        hidden_states,
        position_embeddings,
        cu_seq_lens,
        sp_group=sp_group,
        sp_size=sp_size,
        sp_rank=sp_rank,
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

    backend_options = (
        {"impl": "npu_gbsa_qsa_attention"}
        if os.environ.get("TORCHTURBO_QSA_BACKEND") == "gbsa" else {}
    )
    output = ops.qsa_attention(
        query, key, value, token_ids, cu_seq_lens,
        query_offset=sp_rank * hidden_states.shape[1],
        block_size=self.indexer.compress_ratio,
        dropout=self.attention_dropout if self.training else 0.0,
        softmax_scale=self.scaling,
        target_dtype=get_target_dtype(query, self),
        **backend_options,
    )
    output = output.reshape(*input_shape, -1)
    output = output * torch.sigmoid(gate.reshape(*input_shape, -1))
    return self.o_proj(output), None
