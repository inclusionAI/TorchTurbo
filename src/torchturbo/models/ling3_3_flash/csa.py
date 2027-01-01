"""Ling compressed sparse attention with local queries and global KV."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.distributed import ProcessGroup
from torch.nn import functional as F
from transformers.utils.deprecation import deprecate_kwarg

from torchturbo.ops import ops
from torchturbo.utils.functools import cache

from ..bailing_moe_v3_vl.modeling_bailing_moe_v3_vl import _eager_causal_mask
from ..modules.attention.ulysses import all_gather_sp_with_grad_reduce
from ..modules.comm.comm import gather_from_sequence_parallel_region
from ..modules.moe.moe_utils import MoEAuxLossAutoScaler
from .modeling_bailing_moe_v3_3 import (
    BailingCSAIndexer,
    BailingMoeV3MultiLatentAttention,
)


class _IndexerRMSNorm(nn.Module):
    """Normalize pooled keys in FP32 without the model-wide RMSNorm patch."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight.float() * hidden_states).to(input_dtype)


class Ling33FlashCompressedSparseIndexer(BailingCSAIndexer):
    rms_norm_cls = _IndexerRMSNorm

    def __init__(self, config):
        super().__init__(config)
        scale = config.indexer_softmax_scale
        self.softmax_scale = self.dim**-0.5 if scale is None else scale


@cache
@torch.inference_mode(False)
def _cached_pooling_indices(cu_seq_lens, ratio, device, _version):
    """Restart pooling at each sample, excluding its partial final block."""
    cu = cu_seq_lens.to(device=device, dtype=torch.long)
    counts = cu.diff() // ratio
    # Skip the unpooled tails of earlier samples when mapping blocks to tokens.
    first_blocks = counts.cumsum(0) - counts
    shifts = (cu[:-1] - first_blocks * ratio).repeat_interleave(counts)
    starts = torch.arange(len(shifts), device=device) * ratio + shifts
    return starts, starts[:, None] + torch.arange(ratio, device=device)


def _pooling_indices(cu_seq_lens, ratio, device):
    if cu_seq_lens.is_inference():
        return _cached_pooling_indices.__wrapped__(cu_seq_lens, ratio, device, None)
    return _cached_pooling_indices(cu_seq_lens, ratio, device, cu_seq_lens._version)


def csa_indexer_forward(
    indexer: Ling33FlashCompressedSparseIndexer,
    hidden_states: torch.Tensor,
    q_indexer_input: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    cu_seq_lens: torch.Tensor,
    *,
    query_offset: int = 0,
    sp_group: ProcessGroup | None = None,
    sp_size: int = 1,
    train_indexer: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
    """Project local queries, gather block features once and pool complete keys."""
    if q_indexer_input.size(-1) != indexer.wq_b.in_features:
        raise ValueError("q_indexer_input channel count must match the Indexer projection.")
    hidden = hidden_states[0].detach()
    cos, sin = position_embeddings
    query = indexer.wq_b(q_indexer_input[0].detach()).view(len(hidden), indexer.heads, indexer.dim)
    query = indexer._rotate(query.transpose(0, 1)[None], cos, sin)[0].transpose(0, 1)
    weights = indexer.weights_proj(hidden).float() * (indexer.heads**-0.5) * indexer.softmax_scale

    raw = indexer.wk(hidden)
    gate = indexer.wk_gate(hidden) if indexer.wk_gate is not None else None
    cos, sin = cos[0], sin[0]
    if sp_size > 1:
        parts = [raw, cos, sin] if gate is None else [raw, gate, cos, sin]
        features = gather_from_sequence_parallel_region(
            torch.cat(parts, dim=-1), tensor_parallel_output_grad=train_indexer, group=sp_group,
        )
        # FP32 rotary embeddings can promote the gathered projections under autocast.
        chunks = features.split([part.size(-1) for part in parts], dim=-1)
        raw, cos, sin = chunks[0].to(raw.dtype), chunks[-2], chunks[-1]
        if gate is not None:
            gate = chunks[1].to(gate.dtype)

    starts, members = _pooling_indices(cu_seq_lens, indexer.ratio, hidden.device)
    pooled = indexer._pool_keys(raw[members], gate[members] if gate is not None else None)
    keys = indexer._rotate(pooled[None, None], cos[starts][None], sin[starts][None])[0, 0]
    return ops.csa_indexer(
        query, keys, weights, cu_seq_lens, query_offset=query_offset,
        block_size=indexer.ratio, topk=indexer.budget, train_indexer=train_indexer,
    )


class Ling33FlashMultiLatentAttention(BailingMoeV3MultiLatentAttention):
    """Use standard eager MLA unless training the Indexer or running under Engine."""

    indexer_cls = Ling33FlashCompressedSparseIndexer
    _last_indexer_kl_loss: torch.Tensor | None = None

    @property
    def _train_indexer(self) -> bool:
        if not (self.training and torch.is_grad_enabled() and self.config.indexer_trainable):
            return False
        if not any(p.requires_grad for p in self.indexer.parameters()):
            raise ValueError(
                f"All parameters of model.layers.{self.layer_idx}.attention.indexer are frozen "
                "while indexer_trainable=True. Check freeze_policy or disable Indexer training."
            )
        return True

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        if self._train_indexer:
            return csa_forward(
                self, hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs,
            )
        self._last_indexer_kl_loss = None
        _check_inputs(hidden_states, past_key_values)
        cu = kwargs.get("cu_seq_lens_q")
        if cu is not None:
            attention_mask = None
        elif attention_mask is not None and attention_mask.ndim == 2:
            # Equal labels separated by padding belong to different samples.
            _, runs = torch.unique_consecutive(attention_mask, return_inverse=True)
            attention_mask = (runs + 1).masked_fill(attention_mask == 0, 0)

        if cu is not None or attention_mask is not None:
            length = hidden_states.size(1)
            attention_mask = _eager_causal_mask(
                attention_mask, cu, length, length, hidden_states.dtype, hidden_states.device,
            )
        return super().forward(hidden_states, position_embeddings, attention_mask)


def _check_inputs(hidden_states, past_key_values):
    if past_key_values is not None:
        raise NotImplementedError("CSA training does not support KV-cache decode.")
    if hidden_states.size(0) != 1:
        raise NotImplementedError("Packed CSA requires flattened inputs with batch_size=1.")


def csa_indexer_kl_loss(
    layer: Ling33FlashMultiLatentAttention,
    student: tuple[torch.Tensor, ...],
    cu_seq_lens: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    sp_size: int,
    query_offset: int,
) -> torch.Tensor:
    """Compare the local student slots with a detached, global MLA teacher."""
    indices = student[-1]
    target = ops.csa_kl_target(
        query.detach(), key.detach(), indices, cu_seq_lens, query_offset=query_offset,
        block_size=layer.indexer.ratio, value_dim=layer.kv_lora_rank, softmax_scale=layer.scaling,
    )
    loss = ops.csa_indexer_kl_loss(
        *student, target, cu_seq_lens, query_offset=query_offset, block_size=layer.indexer.ratio,
    )

    # FSDP averages gradients over SP replicas.
    num_tokens = cu_seq_lens[-1].clamp_min(1)
    return loss * (layer.config.dsa_indexer_loss_coeff * sp_size / num_tokens)


def pack_attention_mask(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Move padding to the tail without merging runs on opposite sides of a gap."""
    values, lengths = torch.unique_consecutive(labels, return_counts=True)
    cu = F.pad(lengths[values != 0].cumsum(0, dtype=torch.int32), (1, 0))
    order = torch.argsort(labels.eq(0).int(), stable=True)
    return cu, order


def csa_forward(
    self: Ling33FlashMultiLatentAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values: Any = None,
    cache_position=None,
    *,
    sp_group: ProcessGroup | None = None,
    sp_size: int = 1,
    sp_rank: int = 0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None, None]:
    """Keep Q local and gather KV for packed sequence-parallel CSA."""
    _check_inputs(hidden_states, past_key_values)
    cu = kwargs.get("cu_seq_lens_q")
    if self.training and self.attention_dropout:
        raise NotImplementedError("CSA training requires attention_dropout=0.")
    if sp_size > 1 and cu is None:
        raise NotImplementedError("CSA sequence parallel requires global cu_seq_lens_q.")
    if sp_size > 1 and sp_group is None:
        raise ValueError("Missing CSA sp_group")

    length = hidden_states.size(1)
    query_offset = sp_rank * length
    order = None
    if cu is None:
        if attention_mask is None:
            cu = torch.tensor([0, length], dtype=torch.int32)
        else:
            cu, order = pack_attention_mask(attention_mask.reshape(length).to(hidden_states.device))
            hidden_states = hidden_states.index_select(1, order)
            position_embeddings = tuple(t.index_select(1, order) for t in position_embeddings)

    q_lora, q_pass, q_rot, latent, k_rot = self._project_qkv(hidden_states, position_embeddings)
    block_ids, counts, student = csa_indexer_forward(
        self.indexer, hidden_states, q_lora, position_embeddings, cu, query_offset=query_offset,
        sp_group=sp_group, sp_size=sp_size, train_indexer=self._train_indexer,
    )

    absorbed = torch.einsum("thd,hdr->thr", q_pass[0].transpose(0, 1), self.w_kc.to(q_pass.dtype))
    query = torch.cat((absorbed.to(hidden_states.dtype), q_rot[0].transpose(0, 1)), dim=-1)
    key = torch.cat((latent[0, :, None], k_rot[0].transpose(0, 1)), dim=-1)
    if sp_size > 1:
        key = all_gather_sp_with_grad_reduce(key, 0, sp_group, sp_size)

    loss = None
    if student is not None:
        loss = csa_indexer_kl_loss(self, student, cu, query, key, sp_size, query_offset)

    context = ops.csa_attention(
        query, key, block_ids, counts, cu, query_offset=query_offset,
        block_size=self.indexer.ratio, value_dim=self.kv_lora_rank, softmax_scale=self.scaling,
    )
    output = torch.einsum("thr,hrd->thd", context, self.w_vc.to(context.dtype)).to(hidden_states.dtype)[None]
    output = self._project_output(output, hidden_states)
    if order is not None:
        output = output.index_select(1, order.argsort())
    if loss is not None:
        self._last_indexer_kl_loss = loss.detach()
        output = MoEAuxLossAutoScaler.apply(output, loss)
    else:
        self._last_indexer_kl_loss = None
    return output, None, None
