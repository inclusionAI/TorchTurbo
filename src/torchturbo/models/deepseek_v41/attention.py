"""Packed DeepSeek V4.1 attention adapters installed after SP groups are built."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.distributed import ProcessGroup

from ...ops import ops
from ..modules.attention.ulysses import (
    all_gather_sp_with_grad_reduce,
    slice_input_tensor,
)
from .modeling_deepseek_v41 import (
    AttentionLossInputs,
    DeepseekV41Attention,
    DeepseekV41Compressor,
    DeepseekV41DecoderLayer,
    DeepseekV41Indexer,
    DeepseekV41InnerAttentionOps,
    SharedAttentionState,
    _select_kv_rows,
    get_window_topk_idxs,
)
from .packed_metadata import (
    IndexerLayout,
    PackedAttentionMetadata,
    pack_rows,
)


@dataclass(frozen=True)
class SequenceParallelContext:
    group: ProcessGroup | None
    size: int
    rank: int

    def gather(self, rows: torch.Tensor) -> torch.Tensor:
        return all_gather_sp_with_grad_reduce(rows, dim=1, sp_group=self.group, sp_size=self.size)

    def slice_embedding_input(self, module, args):
        return (slice_input_tensor(args[0], dim=1, group=self.group, rank=self.rank),)

    def gather_compressor_input(self, module, args):
        x, metadata = args
        return self.gather(x), metadata


def window_kv(kv, metadata, *, sp, window_size, ratio):
    if sp is None:
        return kv, None
    history = window_size - 1
    span = metadata.window_span(history if ratio == 0 else None)
    if kv.size(1) <= history:
        # The window may cross several ranks. Release the full gather after slicing.
        return sp.gather(kv)[:, span].clone(), None

    # Only compressed MLA needs the masked prefix for sample-relative block positions.
    # Keep the empty tail on rank zero and padding ranks for backward reduce-scatter.
    tails = sp.gather(kv[:, -history:])
    stop = sp.rank * history
    prefix = metadata.query_start - span.start
    left = tails[:, stop - min(prefix, history):stop]
    local = kv[:, :span.stop - metadata.query_start]
    if prefix == left.size(1):
        return torch.cat((left, local), dim=1), None
    masked = kv.new_zeros(()).expand(kv.size(0), prefix - left.size(1), kv.size(2))
    return torch.cat((masked, left, local), dim=1), None


def project_unpooled_kv(
    self: DeepseekV41Compressor, x: torch.Tensor, metadata: PackedAttentionMetadata, *,
    sp: SequenceParallelContext | None,
) -> torch.Tensor:
    # Ratio 1 has no cross-token pooling. Keep all shards equally sized until gather.
    latent = self.norm(torch.nn.functional.linear(x, self.wkv.weight.to(x.dtype)))
    if sp is not None:
        latent = sp.gather(latent)
    return latent[:, :metadata.layout_source.sample_bounds[-1]]


def compress_csa2(
    self: DeepseekV41Compressor,
    x: torch.Tensor,
    metadata: PackedAttentionMetadata,
) -> torch.Tensor:
    """Emit pre-RoPE complete blocks in global packed order."""
    if self.compress_ratio != 2 or x.size(0) != 1:
        raise ValueError("CSA2 compressor requires a packed row and compression ratio 2.")
    # Keep the original row for both projections. Slicing it here would combine
    # the two BF16 input gradients before the other attention branches.
    source = metadata.layout_source
    latent = ops.csa2_compressor(
        x, self.wkv.weight, self.wgate.weight, source.cpu_cu_seqlens, source.block_bounds(2)[-1], self.head_dim,
    )
    return self.norm(latent).unsqueeze(0)


def compact_shared_kv(
    self: DeepseekV41DecoderLayer,
    hidden_states: torch.Tensor,
    shared: SharedAttentionState,
    metadata: PackedAttentionMetadata,
    yarn_inv_freq: torch.Tensor,
) -> SharedAttentionState:
    """Trim projected keys before their first use and the next checkpoint boundary."""
    state = DeepseekV41DecoderLayer._compute_shared_kv(self, hidden_states, shared, metadata, yarn_inv_freq)
    if metadata.shard_width is None or state.compress_kv.size(1) == 0:
        return state

    layout = metadata.indexer_layout(metadata.shard_width, self.attn.compress_ratio)
    key = state.index_k
    # Never reslice a previous source's keys.
    if self.attn.indexer is not None:
        key = layout.compact(key)
    return state._replace(compress_kv=layout.compact(state.compress_kv), index_k=key)


def _pack(parts: list[torch.Tensor]) -> torch.Tensor:
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def packed_sparse_attention(
    q: torch.Tensor,
    original: torch.Tensor,
    compressed: torch.Tensor | None,
    indices: torch.Tensor | None,
    sinks: torch.Tensor,
    scale: float,
    ratio: int,
    metadata: PackedAttentionMetadata,
    *,
    window_size: int,
) -> torch.Tensor:
    """Run local Q against the visible original and compressed KV prefixes.

    Original KV prefixes and compressed indices are relative to each sample
    in the kernel. The caller retains ownership of sequence collectives.
    """
    shard = metadata.local_queries(q.size(1))
    if original.size(0) != q.size(0) or q.shape[:2] != shard.segment_ids.shape:
        raise ValueError("TND Q and original KV must match the local query shard.")
    history = window_size - 1 if ratio == 0 else None
    offset = metadata.window_offset(original.size(1), q.size(1), history)
    has_compressed = compressed is not None and indices is not None and indices.size(-1) > 0
    layout = metadata.sparse_layout(q.size(1), ratio, indices if has_compressed else None, history)
    block_offset = 0
    if has_compressed and compressed.size(1) != layout.block_count:
        block_offset = metadata.indexer_layout(q.size(1), ratio).storage_offset(compressed.size(1))
    if not layout.groups:
        # Keep the collective gradient edges on a padding-only rank.
        zero = q[:, :0].sum() + original[:, :0].sum() + sinks[:0].sum()
        if compressed is not None:
            zero = zero + compressed[:, :0].sum()
        return zero.to(q.dtype).expand_as(q).contiguous()

    outputs = {}
    for group in layout.groups:
        queries = pack_rows(q, group.query_runs)
        originals = pack_rows(original, group.originals, offset=offset).unsqueeze(1)
        blocks = pack_rows(compressed, group.blocks, offset=block_offset).unsqueeze(1) if group.blocks else None
        result = ops.sparse_flash_mla(
            queries, originals, blocks, group.indices, group.residuals,
            sinks.contiguous(), scale, ratio if group.blocks else 1,
            ori_win_left=window_size - 1, ori_win_right=0,
            cu_seq_lens_q=group.query_cu,
            cu_seq_lens_ori_kv=group.original_cu,
            cu_seq_lens_cmp_kv=group.compressed_cu,
        )
        if len(group.query_runs) == 1:
            outputs[group.query_runs[0].start] = result
        else:
            # Split into views so interleaved groups need just one final concatenation.
            lengths = [rows.stop - rows.start for rows in group.query_runs]
            for rows, part in zip(group.query_runs, result.split(lengths), strict=True):
                outputs[rows.start] = part

    parts = [outputs[start] for start in sorted(outputs)]
    padding = q.size(1) - sum(part.size(0) for part in parts)
    if padding:
        parts.append(q.new_zeros(()).expand(padding, *q.shape[2:]))
    output = _pack(parts).unsqueeze(0)
    if compressed is not None and not any(group.blocks for group in layout.groups):
        output = output + compressed[:, :0].sum()
    return output


def packed_inner_attention(
    self: DeepseekV41InnerAttentionOps, q: torch.Tensor, kv: torch.Tensor,
    window_topk: torch.Tensor | None, kv_compress: torch.Tensor | None,
    compress_topk: torch.Tensor | None, attn_sink: torch.Tensor, *, metadata: PackedAttentionMetadata,
    window_size: int,
) -> torch.Tensor:
    return packed_sparse_attention(
        q, kv, kv_compress, compress_topk, attn_sink, self.softmax_scale,
        self.compress_ratio, metadata, window_size=window_size,
    )


def _pack_indexer_inputs(
    layout: IndexerLayout, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = pack_rows(query, layout.query_runs)
    offset = layout.storage_offset(key.size(1))
    k = key[0, layout.key_span.start - offset:layout.key_span.stop - offset]
    w = pack_rows(weights, layout.query_runs)
    return q.contiguous(), k.unsqueeze(1).contiguous(), w.float().contiguous()


@torch.no_grad()
def select_indexer_blocks(
    self: DeepseekV41Indexer,
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor | None,
    candidates: torch.Tensor | None,
    metadata: PackedAttentionMetadata,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select valid packed rows and map sample-local indices back to global blocks."""
    local_width = q.size(1)
    ratio = self.compress_ratio
    layout = metadata.indexer_layout(local_width, ratio)
    if layout.block_count and index_k is None:
        raise ValueError("Packed Indexer requires the shared index keys.")
    if not layout.query_runs:
        indices = q.new_empty((1, local_width, 0), dtype=torch.int32)
        metadata.record_indexer_selection(indices, ratio, None)
        return indices, None

    query, key, weight = _pack_indexer_inputs(layout, q, index_k, weights)
    kwargs = {
        "cu_seqlens_q": layout.query_cu, "cu_seqlens_k": layout.key_cu,
        "cmp_residual_k": layout.residuals, "cmp_ratio": ratio,
        "candidate_block_size": self.candidate_block_size,
    }
    pool = None
    if candidates is not None and not self.is_candidate_source:
        if self.candidate_source_ratio != ratio:
            raise ValueError("Packed Indexer candidate source and consumer must use the same compression ratio.")
        selected = ops.sparse_lightning_indexer(
            query, key, weight, self.index_topk, candidates, **kwargs,
        )
    else:
        selected, pool = ops.lightning_indexer_v2(
            query, key, weight, self.index_topk,
            candidate_topk_blocks=self.candidate_topk_blocks if self.is_candidate_source else None, **kwargs,
        )
    selected = selected.squeeze(1)
    in_range = (selected >= 0) & (selected < layout.visible)
    global_picks = torch.where(in_range, selected + layout.key_offsets, -1).int()
    if global_picks.size(0) == local_width:
        out = global_picks
    elif len(layout.query_runs) == 1:
        # Only the missing rows need initialization when the valid queries are contiguous.
        start = layout.query_runs[0].start
        padding = global_picks.new_full((local_width - global_picks.size(0), selected.size(-1)), -1)
        out = torch.cat((padding[:start], global_picks, padding[start:]))
    else:
        tokens = _pack([torch.arange(rows.start, rows.stop, device=q.device) for rows in layout.query_runs])
        out = global_picks.new_full((local_width, selected.size(-1)), -1)
        out.index_copy_(0, tokens, global_picks)
    indices = out.unsqueeze(0)
    metadata.record_indexer_selection(indices, ratio, in_range)
    return indices, pool


def packed_indexer_kl_sum(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    selected: torch.Tensor,
    targets: torch.Tensor,
    metadata: PackedAttentionMetadata,
    *,
    ratio: int,
) -> torch.Tensor:
    """Pack only local queries with the visible prefix of each sample's keys."""
    width = query.size(1)
    metadata.validate_selection(width, selected, ratio)
    layout = metadata.indexer_layout(width, ratio)
    if not layout.query_runs:
        return query.reshape(-1)[:0].float().sum() + key.reshape(-1)[:0].sum() + weights.reshape(-1)[:0].sum()

    # Preserve the Indexer slot order so every target stays paired with its key.
    picks = pack_rows(selected, layout.query_runs)
    slots = torch.where(picks >= 0, picks - layout.key_offsets, -1).int()
    probabilities = pack_rows(targets, layout.query_runs)
    return ops.sli_kl_loss(
        *_pack_indexer_inputs(layout, query, key, weights), slots.unsqueeze(1), probabilities.unsqueeze(1),
        cu_seqlens_q=layout.query_cu, cu_seqlens_k=layout.key_cu, cmp_residual_k=layout.residuals,
        cmp_ratio=ratio, max_seqlen_q=layout.max_query, max_seqlen_k=layout.max_key,
    )


def _target_logits(
    q: torch.Tensor, kv: torch.Tensor, slots: torch.Tensor, scale: float,
) -> torch.Tensor:
    rows = _select_kv_rows(kv, slots.clamp_min(0).long()).float()
    logits = (q @ rows.transpose(-1, -2)) * scale
    return logits.masked_fill_(slots.unsqueeze(2) < 0, -torch.inf)


@torch.no_grad()
def compressed_attention_target(
    query: torch.Tensor,
    original: torch.Tensor,
    compressed: torch.Tensor,
    window_slots: torch.Tensor,
    compressed_slots: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    *,
    window_offset: int = 0,
    block_offset: int = 0,
) -> torch.Tensor:
    """Build detached, per-query CSA2 teacher distributions in bounded chunks."""

    def block_target(rows: slice) -> torch.Tensor:
        q = query[:, rows].float()
        picks = compressed_slots[:, rows]
        # Negative slots stay masked after rebasing the compact KV buffers.
        window = window_slots[:, rows]
        if window_offset:
            window = window - window_offset
        if block_offset:
            picks = picks - block_offset
        window_logits = _target_logits(q, original, window, scale)
        compressed_logits = _target_logits(q, compressed, picks, scale)
        sink = sinks.float().view(1, 1, -1, 1).expand(q.size(0), q.size(1), -1, -1)
        joint = torch.cat((window_logits, sink, compressed_logits), dim=-1).softmax(-1)
        # Include SWA and sink in each head before normalizing across compressed keys.
        target = joint[..., -picks.size(-1):].sum(dim=2)
        return target / target.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(target.dtype).tiny)

    # Release the gathered KV and logits before starting the next block.
    block_size = 32
    targets = query.new_empty(compressed_slots.shape, dtype=torch.float32)
    for start in range(0, query.size(1), block_size):
        rows = slice(start, start + block_size)
        targets[:, rows] = block_target(rows)
    return targets


def indexer_attention_loss(
    attention: DeepseekV41Attention,
    inputs: AttentionLossInputs,
) -> torch.Tensor:
    """Compute the local loss contribution without backpropagating into the backbone."""
    if (
        inputs.index_key is None or inputs.compressed is None
        or inputs.selected is None or inputs.selected.size(-1) == 0
    ):
        # Keep zero gradients for FSDP even when only other shards contribute.
        return sum(parameter.reshape(-1)[:0].float().sum() for parameter in attention.indexer.parameters())
    window_slots = inputs.window_slots
    if window_slots is None:
        rows = inputs.metadata.query_span(inputs.query.size(1))
        window_slots = get_window_topk_idxs(
            attention.pre_attention_ops.window_size, inputs.original.size(0), inputs.metadata.segment_ids.size(1),
            inputs.original.device, inputs.metadata.segment_ids, query_start=rows.start, query_end=rows.stop,
        )
    layout = inputs.metadata.indexer_layout(inputs.query.size(1), attention.compress_ratio)
    target = compressed_attention_target(
        inputs.query, inputs.original, inputs.compressed, window_slots, inputs.selected,
        attention.attn_sink, attention.inner_attention_ops.softmax_scale,
        window_offset=inputs.metadata.window_offset(inputs.original.size(1), inputs.query.size(1)),
        block_offset=layout.storage_offset(inputs.compressed.size(1)),
    )
    return packed_indexer_kl_sum(
        inputs.index_query, inputs.index_key, inputs.index_weights, inputs.selected, target,
        inputs.metadata, ratio=attention.compress_ratio,
    )
