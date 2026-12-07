"""Packed QSA using the NPU FlashAttention kernel."""

from __future__ import annotations

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...qsa import blocks_to_token_ids, selected_token_attention
from ...registry import register_op


def flash_attention_forward(*args, **kwargs) -> torch.Tensor:
    from transformers.modeling_flash_attention_utils import _flash_attention_forward

    return _flash_attention_forward(*args, **kwargs)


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


def flash_qsa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    dropout: float = 0.0,
    softmax_scale: float | None = None,
    target_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return selected_token_attention(
        query, key, value, token_ids, run_chunk=_flash_selected_rows,
        dropout=dropout, softmax_scale=softmax_scale, target_dtype=target_dtype,
    )


@register_op(
    op_name="qsa_attention",
    impl_name="npu_flash_qsa_attention",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuFlashQsaAttention(OpImpl):
    def available(self) -> bool:
        try:
            from torch_npu import npu_fusion_attention  # noqa: F401
        except ImportError:
            return False
        return True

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
        return flash_qsa_attention(
            query, key, value, token_ids, dropout=dropout,
            softmax_scale=softmax_scale, target_dtype=target_dtype,
        )
