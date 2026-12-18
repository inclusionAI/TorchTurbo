# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V4.1 text training with packed attention and delayed hyper-connections.

The model applies Engram and publishes shared KV before entering each
non-reentrant decoder checkpoint. Consumers retain the source graph for
backward. Packed masks use positive sample IDs and zero for padding.
"""

import math
from dataclasses import dataclass
from functools import wraps
from typing import Any, NoReturn, Optional, Self

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed import ProcessGroup
from transformers.cache_utils import Cache
from transformers.generation import GenerationConfig, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

from ..modules.attention.ulysses import all_gather_sp_with_grad_reduce
from ..modules.moe.config_converter import get_base_moe_config
from ..modules.moe.experts import GroupedMLP
from ..modules.moe.moe_layer import MoEConfig, MoELayer, MoESubmodules
from ..modules.moe.module import ModuleSpec
from ..modules.moe.router import TopKRouter
from . import packed_metadata as packed
from .configuration_deepseek_v41 import DeepseekV41Config
from .engram.modeling import DeepseekV41Engram, NgramHashState
from .engram.host_embedding import engine_trainable_host_engram

from ...utils.functools import cache


# ---------------------------------------------------------------------------
# Rotary helpers (computed from positions on the fly; no 1M-row tables).
# ---------------------------------------------------------------------------


def _yarn_inv_freq(
    dim: int,
    base: float,
    factor: float,
    original_seq_len: int,
    beta_fast: float,
    beta_slow: float,
) -> torch.Tensor:
    """Inverted frequencies with YaRN correction (v4 formula)."""

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len <= 0:
        return freqs

    def correction_dim(num_rotations):
        return dim * math.log(original_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(correction_dim(beta_fast)), 0)
    high = min(math.ceil(correction_dim(beta_slow)), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
    smooth = 1 - ramp

    return freqs / factor * (1 - smooth) + freqs * smooth


def apply_rope_at_positions(
    x: torch.Tensor,
    inv_freq: torch.Tensor,
    positions: torch.LongTensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Rotate the last dim of ``x`` (the rope part) at the given positions.

    ``x``: [b, s, d] or [b, s, h, d]; ``positions``: [b, s].
    """
    freqs = positions.unsqueeze(-1).float() * inv_freq.float().to(x.device)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    if inverse:
        freqs_cis = freqs_cis.conj()
    x_complex = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if x_complex.ndim == 3:
        freqs_cis = freqs_cis.view(x_complex.size(0), x_complex.size(1), x_complex.size(-1))
    else:
        freqs_cis = freqs_cis.view(x_complex.size(0), x_complex.size(1), 1, x_complex.size(-1))
    x_rotated = torch.view_as_real(x_complex * freqs_cis).flatten(-2)
    return x_rotated.to(x.dtype)


def _rope_tail(
    x: torch.Tensor,
    inv_freq: torch.Tensor,
    positions: torch.LongTensor,
    rope_head_dim: int,
    inverse: bool = False,
) -> torch.Tensor:
    """Rotate only the trailing rope dims of the last dimension, in place of
    the full-tensor in-place style used by the reference implementation."""
    x_nope, x_rope = torch.split(x, [x.size(-1) - rope_head_dim, rope_head_dim], dim=-1)
    x_rope = apply_rope_at_positions(x_rope, inv_freq, positions, inverse=inverse)
    return torch.cat([x_nope, x_rope], dim=-1)


class DeepseekV41RMSNorm(nn.Module):
    """RMSNorm with fp32 compute and cast back to the input dtype."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight.float() * hidden_states).to(dtype)


# ---------------------------------------------------------------------------
# Delayed hyper-connections.
# ---------------------------------------------------------------------------


class DeepseekV4HCSplitSinkhorn(nn.Module):
    """HC Split Sinkhorn for hyper-connections."""

    def __init__(self, hc_mult: int, hc_sinkhorn_iters: int, hc_eps: float):
        super().__init__()
        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = hc_eps

    def forward(self, mixes: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        """Forward pass for HC split sinkhorn."""
        hc_mult = self.hc_mult
        eps = self.hc_eps

        pre, post, comb = mixes.split([hc_mult, hc_mult, hc_mult * hc_mult], dim=-1)
        comb = comb.unflatten(-1, (hc_mult, hc_mult))

        pre = (
            F.sigmoid(pre * hc_scale[0] + hc_base[:hc_mult].unsqueeze(0).unsqueeze(0))
            + eps
        )
        post = 2 * F.sigmoid(
            post * hc_scale[1]
            + hc_base[hc_mult:2 * hc_mult].unsqueeze(0).unsqueeze(0)
        )
        comb = comb * hc_scale[2] + hc_base[2 * hc_mult:].view(
            hc_mult, hc_mult
        ).unsqueeze(0).unsqueeze(0)

        comb = comb.softmax(-1) + eps
        col_sum = comb.sum(-2, keepdim=True)
        comb = comb / (col_sum + eps)

        for _ in range(self.hc_sinkhorn_iters - 1):
            row_sum = comb.sum(-1, keepdim=True)
            comb = comb / (row_sum + eps)
            col_sum = comb.sum(-2, keepdim=True)
            comb = comb / (col_sum + eps)

        return pre, post, comb


class HcPost(nn.Module):
    """HC post-processing: expand 1 -> hc copies.

    Kept as separate module for easy fusion operator substitution.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ):
        # y_k = post_k * x + sum_n comb[n, k] * residual_n. Evaluated as two
        # batched matmuls: the broadcast form materializes a [b, s, n, n, d]
        # fp32 product (2.7 GB at the production shape) that dominates the
        # activation memory budget.
        b, s, n, d = residual.shape
        y = torch.bmm(
            comb.reshape(b * s, n, n).transpose(-1, -2),
            residual.reshape(b * s, n, d).float(),
        )
        y += post.reshape(b * s, n, 1) * x.reshape(b * s, 1, d).float()
        return y.reshape(b, s, n, d).to(x.dtype)


def make_identity_pre_mix(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """Initial one-hot mix: collapse onto copy 0."""
    pre_mix = x.new_zeros(x.size(0), x.size(1), hc_mult, dtype=torch.float32)
    pre_mix[:, :, 0] = 1.0
    return pre_mix


def collapse_hc(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse the hc copies into one, weighted by pre_mix.

    x: [b, s, hc, dim]; pre_mix: [b, s, hc].
    """
    y = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2)
    return y.to(x.dtype)


class DeepseekV41HyperConnections(nn.Module):
    """v4.1 hyper-connections with delayed application.

    Coefficient sets are computed from the stream at each sublayer entry but
    applied one sublayer later: the attention input is collapsed with the
    previous layer's ffn pre-mix, the ffn input with this layer's attention
    pre-mix, and the final collapse with the last layer's ffn pre-mix. This
    is why v4.1 has no learned hc_head parameters (unlike v4).
    """

    def __init__(self, hc_mult: int, sinkhorn_iters: int, hc_eps: float, norm_eps: float):
        super().__init__()
        self.hc_mult = hc_mult
        self.norm_eps = norm_eps
        self.hc_split_sinkhorn = DeepseekV4HCSplitSinkhorn(hc_mult, sinkhorn_iters, hc_eps)

    def mixes(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        """x: [b, s, hc, dim] -> (pre, post, comb) coefficient sets."""
        x_flat = x.flatten(2).float()
        # Normalized over the whole flattened hc*d stream, one statistic per
        # token.
        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x_flat, hc_fn) * rsqrt
        return self.hc_split_sinkhorn(mixes, hc_scale, hc_base)


class DeepseekV41Head(nn.Module):
    """Output head: fp32 projection over the normed collapsed stream."""

    def __init__(self, text_config):
        super().__init__()
        self.vocab_size = text_config.vocab_size
        self.dim = text_config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.vocab_size, self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), self.weight.float())

    def init_weights(self, init_std: float):
        nn.init.trunc_normal_(self.weight, mean=0.0, std=init_std)


# ---------------------------------------------------------------------------
# Packed sliding-window indices.
# ---------------------------------------------------------------------------


@cache
def get_window_topk_idxs(
    window_size: int,
    bsz: int,
    seqlen: int,
    device: torch.device,
    attention_mask: torch.Tensor,
    *,
    query_start: int = 0,
    query_end: Optional[int] = None,
) -> torch.Tensor:
    """Sliding-window candidate positions per query, packed-aware.

    Query bounds select a contiguous shard in global sequence coordinates.
    Rows pack multiple segments; window slots belonging to another segment
    (or to padding) are set to -1 via the sequence-id check. Invalid slots
    stay -1 because the selection ``where(mask, window_topk, -1)`` uses the
    original (already -1) values, never the clamped gather indices.
    """
    if query_end is None:
        query_end = seqlen
    base = torch.arange(query_start, query_end, device=device).unsqueeze(1)
    window_topk = (base - window_size + 1).clamp(0) + torch.arange(
        min(seqlen, window_size), device=device
    )
    window_topk = torch.where(window_topk > base, -1, window_topk)  # [s, w]
    window_topk = window_topk.unsqueeze(0).expand(bsz, -1, -1)

    window_token_indices = window_topk.clamp_min(0).reshape(bsz, -1)
    batch_index = torch.arange(bsz, device=device).unsqueeze(1)
    window_ids = attention_mask[batch_index, window_token_indices].view_as(window_topk)
    query_ids = attention_mask[:, query_start:query_end].unsqueeze(-1)
    mask = (window_ids == query_ids) & (query_ids > 0)
    return torch.where(mask, window_topk, torch.full_like(window_topk, -1))


# ---------------------------------------------------------------------------
# Two-level candidate pre-filtering (hierarchical sparse indexer level 1).
# ---------------------------------------------------------------------------


def select_candidate_blocks_packed(
    index_score: torch.Tensor,
    block_ids: torch.Tensor,
    block_positions: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.LongTensor,
    ratio: int,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Keep the ``topk_blocks`` best candidate blocks per query.

    Candidate groups restart at each packed sample, just as they do for
    separate reference-model forwards. Invisible entries have score -inf.
    The group containing the query's newest complete KV block is pinned in.
    Returns a bool mask shaped like ``index_score`` (True = inside the pool).
    """
    keep = torch.zeros_like(index_score, dtype=torch.bool)
    if index_score.size(-1) == 0:
        return keep
    for batch in range(index_score.size(0)):
        starts, ends, sample_ids = packed._segment_spans(block_ids[batch])
        for start, end, sample_id in zip(starts.tolist(), ends.tolist(), sample_ids.tolist()):
            scores = index_score[batch, :, start:end]
            scores = F.pad(scores, (0, -(end - start) % block_size), value=float("-inf"))
            scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
            visible = (
                (block_positions[batch, start:end].unsqueeze(0)
                 < (((position_ids[batch] + 1) // ratio) * ratio).unsqueeze(-1))
                & (attention_mask[batch] == sample_id).unsqueeze(-1)
            ).sum(-1, keepdim=True)
            last_group = (visible - 1) // block_size
            groups = torch.arange(scores.size(-1), device=scores.device)
            scores = scores.masked_fill(groups == last_group, float("inf"))
            top = scores.topk(min(topk_blocks, scores.size(-1)), dim=-1)
            selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(
                -1, top.indices, top.values > float("-inf")
            )
            keep[batch, :, start:end] = selected.repeat_interleave(block_size, dim=-1)[:, :end-start]
    return keep


# ---------------------------------------------------------------------------
# CSA2 shared slots.
#
# The four slot tensors (compressed KV, index K, top-k indices, candidate
# blocks) flow between layers EXPLICITLY: the model loop resolves them at
# forward time and passes them as arguments to every layer, so a
# checkpointed layer recompute replays against the exact same tensors.
# A mutable shared object would break under reverse-order recomputation
# (later index sources overwrite slots that earlier layers' recomputes
# would then misread). kv-source production runs in publish_shared,
# OUTSIDE the checkpointed region, keeping its autograd graph alive.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Compressor and indexer.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SequenceParallelContext:
    group: ProcessGroup | None
    size: int
    rank: int

    def gather(self, rows: torch.Tensor) -> torch.Tensor:
        return all_gather_sp_with_grad_reduce(rows, dim=1, sp_group=self.group, sp_size=self.size)

    def span(self, local_width: int) -> slice:
        start = self.rank * local_width
        return slice(start, start + local_width)


def compress_packed_kv(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.LongTensor,
    ratio: int,
    head_dim: int,
    overlap: bool,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Pool all complete packed blocks without per-segment device launches."""
    block_ids, block_positions, block_starts, block_valid = (
        packed._packed_compress_block_metadata(attention_mask, ratio, position_ids)
    )
    num_blocks = block_ids.size(1)
    if num_blocks == 0:
        return None, block_positions

    block_offsets = torch.arange(ratio, device=kv.device).view(1, 1, -1)
    token_indices = block_starts.unsqueeze(-1) + block_offsets
    flat_indices = token_indices.flatten(1)
    block_kv = kv.gather(
        1, flat_indices.unsqueeze(-1).expand(-1, -1, kv.size(-1))
    ).view(kv.size(0), num_blocks, ratio, kv.size(-1))
    block_score = score.gather(
        1, flat_indices.unsqueeze(-1).expand(-1, -1, score.size(-1))
    ).view(score.size(0), num_blocks, ratio, score.size(-1))
    block_score = block_score + ape

    if overlap:
        same_segment = (
            block_valid[:, 1:]
            & block_valid[:, :-1]
            & (block_ids[:, 1:] == block_ids[:, :-1])
            & (block_starts[:, 1:] == block_starts[:, :-1] + ratio)
        )
        same_segment = torch.cat(
            (torch.zeros_like(block_valid[:, :1]), same_segment), dim=1
        )
        previous_kv = torch.cat(
            (
                torch.zeros_like(block_kv[:, :1, :, :head_dim]),
                block_kv[:, :-1, :, :head_dim],
            ),
            dim=1,
        )
        previous_score = torch.cat(
            (
                torch.full_like(
                    block_score[:, :1, :, :head_dim], float("-inf")
                ),
                block_score[:, :-1, :, :head_dim],
            ),
            dim=1,
        )
        previous_kv = torch.where(
            same_segment[:, :, None, None],
            previous_kv,
            torch.zeros_like(previous_kv),
        )
        previous_score = torch.where(
            same_segment[:, :, None, None],
            previous_score,
            torch.full_like(previous_score, float("-inf")),
        )
        block_kv = torch.cat((previous_kv, block_kv[..., head_dim:]), dim=2)
        block_score = torch.cat(
            (previous_score, block_score[..., head_dim:]), dim=2
        )

    valid = block_valid[:, :, None, None]
    block_kv = torch.where(valid, block_kv, 0)
    block_score = torch.where(valid, block_score, 0)
    compressed = (block_kv * block_score.softmax(dim=2)).sum(dim=2)
    return compressed * block_valid.unsqueeze(-1), block_positions


class DeepseekV41Compressor(nn.Module):
    """Packed KV compressor.

    ratio == 1 is a plain bf16 projection (no gate); ratio > 1 pools ratio
    tokens with a learned softmax gate in fp32 (wkv/wgate stored fp32). Both
    paths emit the PRE-rope latent for the packed complete blocks, ordered by
    the block list built by ``packed_metadata``.
    """

    def __init__(self, config, compress_ratio: int):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.head_dim = config.head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.norm = DeepseekV41RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if compress_ratio > 1:
            self.wkv = nn.Linear(config.hidden_size, self.head_dim, bias=False, dtype=torch.float32)
            self.wgate = nn.Linear(config.hidden_size, self.head_dim, bias=False, dtype=torch.float32)
        else:
            self.wkv = nn.Linear(config.hidden_size, self.head_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """Return the pre-rope latent [b, T, head_dim], including T=0."""
        dtype = x.dtype
        if self.compress_ratio > 1:
            # Compute in FP32 with the weights exposed by FSDP for this forward.
            kv = F.linear(x.float(), self.wkv.weight.float())
            score = F.linear(x.float(), self.wgate.weight.float())
        else:
            kv = F.linear(x, self.wkv.weight.to(x.dtype))
            score = torch.zeros_like(kv)
        # v4.1 has no learned position bias; a zero ape keeps the shared
        # packed pooling helper on the plain softmax path.
        ape = torch.zeros(
            self.compress_ratio, self.head_dim, dtype=score.dtype, device=x.device
        )
        latent, _ = compress_packed_kv(
            kv,
            score,
            ape,
            attention_mask,
            position_ids,
            self.compress_ratio,
            self.head_dim,
            overlap=False,
        )
        if latent is None:
            # Empty samples still enter the compressor gradient reductions.
            latent = kv[:, :0] + score[:, :0]
        return self.norm(latent.to(dtype))

    def init_weights(self, _init_std: float):
        for linear in [self.wkv] + ([self.wgate] if self.compress_ratio > 1 else []):
            nn.init.trunc_normal_(linear.weight, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.norm.weight, mean=1, std=0.02)


class DeepseekV41Indexer(nn.Module):
    """Lightning indexer over the shared compressed KV (no hadamard, no fp4).

    ``owns_k`` layers (kv sources) project their own compressor latent into
    index keys and publish them; the rest score against ``shared.index_k``.
    The candidate-source layer publishes the level-1 block pool; later index
    sources mask their scores into that pool.
    """

    def __init__(self, config, compress_ratio: int, owns_k: bool, is_candidate_source: bool):
        super().__init__()
        self.sequence_parallel = None
        self.compress_ratio = compress_ratio
        self.owns_k = owns_k
        self.is_candidate_source = is_candidate_source
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.q_lora_rank = config.q_lora_rank
        self.softmax_scale = self.head_dim ** -0.5
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        source_id = config.candidate_source_layer_id
        self.candidate_source_ratio = (
            config.compress_ratios[source_id]
            if 0 <= source_id < len(config.compress_ratios) else None
        )

        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        if self.owns_k:
            self.wk = nn.Linear(config.head_dim, self.head_dim, bias=False)
            self.k_norm = DeepseekV41RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def compute_index_k(
        self,
        latent: torch.Tensor,
        inv_freq: torch.Tensor,
        block_positions: torch.LongTensor,
    ) -> torch.Tensor:
        """Project this layer's pre-rope latent into shared index keys
        (kv sources only; the tail rotates at block-start positions)."""
        k = self.k_norm(self.wk(latent))
        return _rope_tail(k, inv_freq, block_positions, self.rope_head_dim)

    def score(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        index_k: torch.Tensor,
        inv_freq: torch.Tensor,
        candidates: Optional[torch.Tensor],
        attention_mask: torch.Tensor,
        position_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Score shared keys and return the top-k indices and optional candidate pool.

        ``index_k``: the group's shared index keys. ``candidates`` masks
        scores into the candidate-source block pool when present.
        The returned indices use -1 padding.
        """
        q, weights = self.project_queries(x, qr, inv_freq, position_ids)
        return self._select_blocks(q, weights, index_k, candidates, attention_mask, position_ids)

    def project_queries(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        inv_freq: torch.Tensor,
        position_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project local indexer queries and weights, including query RoPE."""
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = _rope_tail(q, inv_freq, position_ids, self.rope_head_dim)
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)
        return q, weights

    def _select_blocks(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k: torch.Tensor,
        candidates: Optional[torch.Tensor],
        attention_mask: torch.Tensor,
        position_ids: torch.LongTensor,
    ):
        bsz, seqlen = q.shape[:2]
        global_position_ids = position_ids
        local_mask = attention_mask
        if self.sequence_parallel is not None and self.sequence_parallel.size > 1:
            global_position_ids = packed.metadata_from_segments(attention_mask).position_ids
            local_mask = attention_mask[:, self.sequence_parallel.span(seqlen)]
        block_ids, block_positions = packed.packed_compress_kv_ids_and_positions(
            attention_mask, self.compress_ratio, global_position_ids
        )
        num_blocks = block_ids.size(1)
        if index_k is None or index_k.size(1) != num_blocks:
            return None, None

        # Index scores in FP32 so the top-k decisions are numerically stable
        # (FSDPTurbo reference: bf16 ties would flip block selection).
        index_score = torch.einsum("bshd,btd->bsht", q.float(), index_k.float())
        index_score = (index_score.relu_() * weights.float().unsqueeze(-1)).sum(dim=2)

        invisible = packed.packed_compress_mask(
            local_mask,
            block_ids.unsqueeze(1),
            block_positions.unsqueeze(1),
            self.compress_ratio,
            position_ids,
        )
        invisible = invisible | (local_mask <= 0).unsqueeze(-1)
        if not self.is_candidate_source and candidates is not None:
            invisible = invisible | ~candidates
        index_score = index_score.masked_fill(invisible, float("-inf"))

        new_candidates = None
        if self.is_candidate_source:
            new_candidates = select_candidate_blocks_packed(
                index_score,
                block_ids,
                block_positions,
                local_mask,
                position_ids,
                self.compress_ratio,
                self.candidate_topk_blocks,
                self.candidate_block_size,
            )

        topk = min(self.index_topk, num_blocks)
        if topk == 0:
            return index_score.new_full((bsz, seqlen, 0), -1, dtype=torch.long), new_candidates
        idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values

        invalid = invisible.gather(-1, idxs)
        return torch.where(invalid, -1, idxs), new_candidates

    def init_weights(self, _init_std: float):
        for linear in [self.wq_b, self.weights_proj]:
            nn.init.trunc_normal_(linear.weight, mean=0.0, std=0.02)
        if self.owns_k:
            nn.init.trunc_normal_(self.wk.weight, mean=0.0, std=0.02)
            nn.init.trunc_normal_(self.k_norm.weight, mean=1, std=0.02)


# ---------------------------------------------------------------------------
# Attention: pre / inner / post structure (kept for SP patching, see v4).
# ---------------------------------------------------------------------------


class DeepseekV41PreAttentionOps(nn.Module):
    """Projections, window KV, and the shared compressed KV production."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.sequence_parallel = None
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.eps = config.rms_norm_eps
        self.compress_ratio = config.compress_ratios[layer_idx]
        self.window_size = config.sliding_window

    def forward(
        self,
        x: torch.Tensor,
        freqs_inv_plain: torch.Tensor,
        freqs_inv_yarn: torch.Tensor,
        wq_a,
        q_norm,
        wq_b,
        wkv,
        kv_norm,
        indexer,
        compress_kv: Optional[torch.Tensor],
        index_k: Optional[torch.Tensor],
        topk_idxs: Optional[torch.Tensor],
        candidates: Optional[torch.Tensor],
        attention_mask: torch.Tensor,
        position_ids: torch.LongTensor,
    ):
        """Returns (q, window kv, window topk, kv_compress, new_topk).

        ``new_topk`` is set only by Reindex layers (index sources without
        their own compressor): they run the indexer inside this call. All
        other compressed-KV layers consume the ``topk_idxs`` argument.
        """
        bsz, seqlen, _ = x.size()
        # Layers with compressed KV rope everything with the compress table
        # (YaRN + compress_rope_theta); pure sliding-window layers use the
        # plain table (matches the reference implementation).
        inv_freq = freqs_inv_yarn if self.compress_ratio > 0 else freqs_inv_plain
        rd = self.rope_head_dim

        qr = q_norm(wq_a(x))
        q = wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = _rope_tail(q, inv_freq, position_ids, rd)

        kv = kv_norm(wkv(x))
        kv = _rope_tail(kv, inv_freq, position_ids, rd)

        query_start = 0
        if self.sequence_parallel is not None:
            kv = self.sequence_parallel.gather(kv)
            query_start = self.sequence_parallel.span(seqlen).start
        window_topk = get_window_topk_idxs(
            self.window_size, bsz, kv.shape[1], x.device, attention_mask,
            query_start=query_start, query_end=query_start + seqlen,
        )

        new_topk = None
        if self.compress_ratio > 0:
            if indexer is not None:
                # Reindex layer: score the shared index keys here so the
                # recomputation is self-contained.
                new_topk, _ = indexer.score(
                    x, qr, index_k, inv_freq, candidates, attention_mask, position_ids
                )
            else:
                new_topk = topk_idxs

        return q, kv, window_topk, compress_kv, new_topk


def _select_kv_rows(kv_states: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Pick KV rows by index without materializing ``[b, seq, kv_len, dim]``.

    ``kv_states`` is ``[b, kv_len, dim]`` and ``indices`` is ``[b, seq, topk]``
    (already clamped to ``>= 0``). ``torch.gather`` on an expanded KV makes
    NPU allocate the full broadcast, which is larger than one die at 4k.
    ``index_select`` only writes the selected rows, ``[b, seq, topk, dim]``.
    """
    bsz, seqlen, topk = indices.shape
    kv_len, head_dim = kv_states.shape[1], kv_states.shape[-1]
    offsets = torch.arange(bsz, device=indices.device, dtype=indices.dtype)
    flat_index = (indices + offsets.view(bsz, 1, 1) * kv_len).reshape(-1)
    rows = kv_states.contiguous().view(bsz * kv_len, head_dim)
    return rows.index_select(0, flat_index).view(bsz, seqlen, topk, head_dim)


class DeepseekV41InnerAttentionOps(nn.Module):
    """Indexed sparse attention over the selected KV positions.

    Process selected KV rows in 64-index blocks, matching the reference
    online softmax. Round the unnormalized weights to the KV dtype before
    multiplying by V and normalize the FP32 accumulator after adding the
    attention sink. Negative indices are masked out.
    """

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.compress_ratio = config.compress_ratios[layer_idx]
        self.softmax_scale = config.head_dim ** -0.5

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        window_topk: torch.Tensor,
        kv_compress: Optional[torch.Tensor],
        compress_topk: Optional[torch.Tensor],
        attn_sink: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if kv_compress is None:
            topk_idxs = window_topk
            kv_states = kv
        elif compress_topk is None:
            # Keep a zero-size edge to the producer when this rank has no blocks.
            topk_idxs = window_topk
            kv_states = torch.cat([kv, kv_compress[:, :0]], dim=1)
        else:
            # Shift the compressed block indices past the window KV.
            compress_topk = torch.where(
                compress_topk >= 0, compress_topk + kv.size(1), compress_topk
            )
            topk_idxs = torch.cat([window_topk, compress_topk], dim=-1)
            kv_states = torch.cat([kv, kv_compress], dim=1)

        query = q.float()
        row_max = torch.full_like(query[..., 0], -1e30)
        denominator = torch.zeros_like(row_max)
        accumulator = torch.zeros_like(query)
        block_size = 64
        for start in range(0, topk_idxs.size(-1), block_size):
            indices = topk_idxs[..., start : start + block_size]
            values = _select_kv_rows(kv_states, indices.clamp_min(0).long()).float()
            scores = (query @ values.transpose(-1, -2)) * self.softmax_scale
            scores = scores.masked_fill(indices.unsqueeze(2) < 0, float("-inf"))
            next_max = torch.maximum(row_max, scores.amax(dim=-1))
            rescale = torch.exp(row_max - next_max)
            weights = torch.exp(scores - next_max.unsqueeze(-1))
            denominator = denominator * rescale + weights.sum(dim=-1)
            weighted_values = weights.to(kv_states.dtype).float() @ values
            accumulator = accumulator * rescale.unsqueeze(-1) + weighted_values
            row_max = next_max

        # All-masked rows have a zero numerator. Avoid exp(sink - (-1e30))
        # on these rows so that the sink gradient also stays finite.
        sink_delta = torch.where(denominator > 0, attn_sink.float() - row_max, 0.0)
        denominator = denominator + torch.exp(sink_delta)
        return (accumulator / denominator.unsqueeze(-1)).to(q.dtype)



class DeepseekV41PostAttentionOps(nn.Module):
    """Inverse rope on the output tail plus the grouped low-rank output
    projection."""

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.o_lora_rank = config.o_lora_rank
        self.n_groups = config.o_groups
        self.rope_head_dim = config.qk_rope_head_dim
        self.head_dim = config.head_dim

    def forward(
        self,
        o: torch.Tensor,
        inv_freq: torch.Tensor,
        position_ids: torch.LongTensor,
        bsz: int,
        seqlen: int,
        n_local_groups: int,
        wo_a,
        wo_b,
    ):
        o = _rope_tail(o, inv_freq, position_ids, self.rope_head_dim, inverse=True)
        o = o.view(bsz, seqlen, n_local_groups, -1)
        wo_a_weight = wo_a.weight.view(n_local_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a_weight)
        return wo_b(o.reshape(bsz, seqlen, -1))


@torch.no_grad()
def compressed_attention_target(
    query: torch.Tensor,
    original: torch.Tensor,
    compressed: torch.Tensor,
    window_slots: torch.Tensor,
    compressed_slots: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Retain the joint attention mass assigned to each selected compressed slot."""
    # Bound the temporary KV gather even when the full query shard is long.
    targets = []
    for start in range(0, query.size(1), 32):
        stop = start + 32
        q = query[:, start:stop].float()
        window = window_slots[:, start:stop]
        picks = compressed_slots[:, start:stop]
        window_rows = _select_kv_rows(original, window.clamp_min(0).long()).float()
        compressed_rows = _select_kv_rows(compressed, picks.clamp_min(0).long()).float()
        window_logits = (q @ window_rows.transpose(-1, -2)) * scale
        compressed_logits = (q @ compressed_rows.transpose(-1, -2)) * scale
        window_logits = window_logits.masked_fill(window.unsqueeze(2) < 0, -torch.inf)
        compressed_logits = compressed_logits.masked_fill(picks.unsqueeze(2) < 0, -torch.inf)
        sink = sinks.float().view(1, 1, -1, 1).expand(q.size(0), q.size(1), -1, -1)
        joint = torch.cat((window_logits, sink, compressed_logits), dim=-1).softmax(-1)
        targets.append(joint[..., -picks.size(-1):].mean(dim=2))
    return torch.cat(targets, dim=1)


def layer_indexer_kl_sum(
    attention: "DeepseekV41Attention",
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    attention_query: torch.Tensor,
    original: torch.Tensor,
    compressed: torch.Tensor | None,
    window_slots: torch.Tensor,
    selected: torch.Tensor | None,
    key: torch.Tensor | None,
    metadata: packed.PackedAttentionMetadata,
    supervised: torch.Tensor,
) -> torch.Tensor | None:
    indexer = attention.indexer
    if indexer is None:
        return None
    if key is None or compressed is None or selected is None or selected.size(-1) == 0:
        # A different DP replica may use these parameters in the same step.
        return sum(parameter.reshape(-1)[:0].float().sum() for parameter in indexer.parameters())
    # Main attention supplies the detached target. Only the Indexer
    # projections, including the source key projection, receive the KL gradient.
    with torch.no_grad():
        normalized = attention.q_norm(attention.wq_a(hidden_states))
    query, weights = indexer.project_queries(
        hidden_states.detach(), normalized, attention.inv_freq_yarn, position_ids,
    )
    target = compressed_attention_target(
        attention_query, original, compressed, window_slots, selected,
        attention.attn_sink, attention.inner_attention_ops.softmax_scale,
    )
    from .npu import packed_indexer_kl_sum

    return packed_indexer_kl_sum(
        query, key, weights, selected, target, supervised, metadata,
        ratio=attention.compress_ratio, sp_rank=attention.sequence_parallel.rank,
    )


class DeepseekV41Attention(nn.Module):
    """Latent attention with sliding window plus CSA2 compressed KV.

    Parameters are defined here directly (checkpoint-compatible names);
    the compressor exists only on kv-source layers and the indexer only on
    index-source layers.
    """

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.n_groups = config.o_groups
        self.eps = config.rms_norm_eps
        self.compress_ratio = config.compress_ratios[layer_idx]
        self.is_kv_source = layer_idx in config.kv_source_layer_ids
        self.is_index_source = layer_idx in config.index_source_layer_ids

        self.q_lora_rank = config.q_lora_rank
        self.wq_a = nn.Linear(config.hidden_size, self.q_lora_rank, bias=False)
        self.q_norm = DeepseekV41RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.kv_norm = DeepseekV41RMSNorm(self.head_dim, self.eps)

        self.o_lora_rank = config.o_lora_rank
        self.wo_a = nn.Linear(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * self.o_lora_rank,
            bias=False,
        )
        self.wo_b = nn.Linear(self.n_groups * self.o_lora_rank, config.hidden_size, bias=False)
        self.attn_sink = nn.Parameter(torch.empty(self.n_heads, dtype=torch.float32))

        if self.is_kv_source:
            self.compressor = DeepseekV41Compressor(config, self.compress_ratio)
        self.indexer: DeepseekV41Indexer | None = None
        if self.is_index_source:
            self.indexer = DeepseekV41Indexer(
                config,
                self.compress_ratio,
                owns_k=self.is_kv_source,
                is_candidate_source=layer_idx == config.candidate_source_layer_id,
            )

        self.pre_attention_ops = DeepseekV41PreAttentionOps(config, layer_idx)
        self.inner_attention_ops = DeepseekV41InnerAttentionOps(config, layer_idx)
        self.post_attention_ops = DeepseekV41PostAttentionOps(config)
        self.sequence_parallel = None

        # Lazy rope frequencies: plain (theta, no YaRN) and compress
        # (YaRN + compress theta). Built on first use; None buffers are
        # skipped by FSDP/to_empty.
        self.register_buffer("inv_freq_plain", None, persistent=False)
        self.register_buffer("inv_freq_yarn", None, persistent=False)

    def _ensure_inv_freq(self, device: torch.device):
        if self.inv_freq_plain is None:
            dim = self.rope_head_dim
            freqs = 1.0 / (
                self.config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
            )
            self.inv_freq_plain = freqs.to(device)
        if self.inv_freq_yarn is None:
            self.inv_freq_yarn = _yarn_inv_freq(
                self.rope_head_dim,
                self.config.compress_rope_theta,
                self.config.rope_factor,
                self.config.original_max_position_embeddings,
                self.config.beta_fast,
                self.config.beta_slow,
            ).to(device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        compress_kv: Optional[torch.Tensor],
        index_k: Optional[torch.Tensor],
        topk_idxs: Optional[torch.Tensor],
        candidates: Optional[torch.Tensor],
        attention_mask: torch.Tensor = None,
        position_ids: torch.LongTensor = None,
        sft_kl_supervised: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        bsz, seqlen, _ = hidden_states.size()
        self._ensure_inv_freq(hidden_states.device)

        # Only Reindex layers (index source without their own compressor)
        # run the indexer inside the layer; kv sources got their top-k from
        # publish_shared.
        indexer = (
            self.indexer
            if self.is_index_source and not self.is_kv_source
            else None
        )

        q, kv, window_topk, kv_compress, new_topk = self.pre_attention_ops(
            hidden_states,
            self.inv_freq_plain,
            self.inv_freq_yarn,
            self.wq_a,
            self.q_norm,
            self.wq_b,
            self.wkv,
            self.kv_norm,
            indexer,
            compress_kv,
            index_k,
            topk_idxs,
            candidates,
            attention_mask,
            position_ids,
        )

        used_topk = new_topk if new_topk is not None else topk_idxs
        if self.compress_ratio == 0:
            # Shared slots persist across the decoder stack. SWA layers only
            # consume original KV, even after a preceding CSA source.
            kv_compress = used_topk = None
        auxiliary_sum = None
        if self.sequence_parallel is None:
            o = self.inner_attention_ops(q, kv, window_topk, kv_compress, used_topk, self.attn_sink)
        else:
            from .npu import packed_sparse_attention

            metadata = packed.metadata_from_segments(attention_mask)
            o = packed_sparse_attention(
                q, kv, kv_compress, used_topk, self.attn_sink, self.inner_attention_ops.softmax_scale,
                self.compress_ratio, metadata, self.sequence_parallel.rank,
            )
            if sft_kl_supervised is not None:
                auxiliary_sum = layer_indexer_kl_sum(
                    self, hidden_states, position_ids, q, kv, kv_compress, window_topk,
                    used_topk, index_k, metadata, sft_kl_supervised,
                )

        inv_freq = self.inv_freq_yarn if self.compress_ratio > 0 else self.inv_freq_plain
        attn_output = self.post_attention_ops(
            o,
            inv_freq,
            position_ids,
            bsz,
            seqlen,
            self.n_groups,
            self.wo_a,
            self.wo_b,
        )
        if sft_kl_supervised is not None:
            return attn_output, new_topk, auxiliary_sum
        return attn_output, new_topk

    def init_weights(self, init_std: float):
        for linear in [self.wq_a, self.wq_b, self.wkv, self.wo_a, self.wo_b]:
            nn.init.trunc_normal_(linear.weight, mean=0.0, std=init_std)
        nn.init.trunc_normal_(self.q_norm.weight, mean=1, std=0.02)
        nn.init.trunc_normal_(self.kv_norm.weight, mean=1, std=0.02)
        nn.init.trunc_normal_(self.attn_sink, mean=0.0, std=init_std)
        if self.is_kv_source:
            self.compressor.init_weights(init_std)
        if self.is_index_source:
            self.indexer.init_weights(init_std)


def select_experts(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    score_func: str,
    temperature: float,
    normalize: bool,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = logits / temperature
    if score_func == "softmax":
        scores = scores.softmax(dim=-1)
    elif score_func == "sigmoid":
        scores = scores.sigmoid()
    else:
        scores = F.softplus(scores).sqrt()

    indices = (scores + bias).topk(topk, dim=-1).indices
    weights = scores.gather(1, indices)
    if normalize and topk > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * route_scale, indices


class DeepseekV41Gate(nn.Module):
    """noaux_tc gating: the bias steers selection only; routing weights come
    from the unbiased scores. The checkpoint stores the selection bias in FP32.
    """

    def __init__(self, text_config, vision_enabled: bool):
        super().__init__()
        self.topk = text_config.num_experts_per_tok
        self.score_func = text_config.scoring_func
        self.gate_temp = text_config.gate_temp
        self.norm_topk_prob = text_config.norm_topk_prob
        self.route_scale = text_config.routed_scaling_factor

        self.weight = nn.Parameter(
            torch.empty(text_config.n_routed_experts, text_config.hidden_size)
        )
        self.bias = nn.Parameter(
            torch.empty(text_config.n_routed_experts, dtype=torch.float32),
            requires_grad=False,
        )
        if vision_enabled:
            self.bias_vl = nn.Parameter(
                torch.empty(text_config.n_routed_experts, dtype=torch.float32)
            )
        else:
            self.bias_vl = None

    def forward(self, hidden_states: torch.Tensor):
        """x: [n, dim]."""
        logits = F.linear(hidden_states.float(), self.weight.float())
        return select_experts(
            logits, self.bias, self.topk, self.score_func, self.gate_temp,
            self.norm_topk_prob, self.route_scale,
        )

    def init_weights(self, _init_std: float):
        nn.init.trunc_normal_(self.weight, mean=0.0, std=_init_std)
        nn.init.zeros_(self.bias)
        if self.bias_vl is not None:
            nn.init.zeros_(self.bias_vl)


class DeepseekV41Expert(nn.Module):
    """SwiGLU FFN with the training clamps (up clamped both sides, gate from
    above)."""

    def __init__(self, text_config):
        super().__init__()
        self.swiglu_limit = text_config.swiglu_limit
        self.w1 = nn.Linear(text_config.hidden_size, text_config.moe_intermediate_size, bias=False)
        self.w2 = nn.Linear(text_config.moe_intermediate_size, text_config.hidden_size, bias=False)
        self.w3 = nn.Linear(text_config.hidden_size, text_config.moe_intermediate_size, bias=False)

    def _activate(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gate, up = gate.float(), up.float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        return F.silu(gate) * up

    def forward(self, x: torch.Tensor, weights: Optional[torch.Tensor] = None):
        dtype = x.dtype
        x = self._activate(self.w1(x), self.w3(x))
        if weights is not None:
            x = x * weights
        return self.w2(x.to(dtype))


class DeepseekV41MoE(nn.Module):
    """Reference MoE (per-expert loop). The parallel plan replaces this with
    the fused MoELayer + GroupedMLP and reuses shared_experts."""

    def __init__(self, text_config, layer_idx: int, vision_enabled: bool):
        super().__init__()
        # parallel_plan reads this to pick the per-layer swiglu clamp.
        self.layer_idx = layer_idx
        self.dim = text_config.hidden_size
        self.n_routed_experts = text_config.n_routed_experts
        self.gate = DeepseekV41Gate(text_config, vision_enabled)
        self.experts = nn.ModuleList(
            [DeepseekV41Expert(text_config) for _ in range(self.n_routed_experts)]
        )
        assert text_config.n_shared_experts == 1
        self.shared_experts = DeepseekV41Expert(text_config)

    def forward(self, hidden_states: torch.Tensor):
        shape = hidden_states.size()
        x = hidden_states.view(-1, self.dim)
        weights, indices = self.gate(x)
        y = torch.zeros_like(x, dtype=torch.float32)
        for i in range(self.n_routed_experts):
            mask = indices == i
            if mask.any():
                idx, top = torch.where(mask)
                y[idx] += self.experts[i](x[idx], weights[idx, top].unsqueeze(-1))
        y += self.shared_experts(x)
        return y.type_as(x).view(shape)

    def init_weights(self, init_std: float):
        self.gate.init_weights(init_std)
        for expert in self.experts:
            for linear in [expert.w1, expert.w2, expert.w3]:
                nn.init.trunc_normal_(linear.weight, mean=0.0, std=init_std)
        for linear in [self.shared_experts.w1, self.shared_experts.w2, self.shared_experts.w3]:
            nn.init.trunc_normal_(linear.weight, mean=0.0, std=init_std)


class DeepseekV41Router(TopKRouter):
    """Use the checkpoint correction bias only for selection."""

    def __init__(self, config: MoEConfig, native: DeepseekV41MoE) -> None:
        super().__init__(config, layer_number=native.layer_idx)
        self.temperature = native.gate.gate_temp
        self.normalize = native.gate.norm_topk_prob
        self.scale = native.gate.route_scale

    def forward(
        self, input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(input.flatten(0, -2).float(), self.weight.float())
        selected, indices = select_experts(
            logits, self.expert_bias, self.topk, self.score_function,
            self.temperature, self.normalize, self.scale,
        )
        probs = torch.zeros_like(logits).scatter(1, indices, selected)
        routing_map = torch.zeros_like(logits, dtype=torch.bool).scatter(1, indices, True)
        return probs, routing_map, indices


class DeepseekV41GroupedMLP(GroupedMLP):
    """Apply route probabilities before the only rounding between FC1 and FC2."""

    def activation_func_with_probs(
        self, hidden_states: torch.Tensor, probs: torch.Tensor,
    ) -> torch.Tensor:
        gate, up = hidden_states.float().chunk(2, dim=-1)
        if self.swiglu_limit > 0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return (F.silu(gate) * up * probs).to(hidden_states.dtype)


class DeepseekV41MoELayer(MoELayer):
    """Preserve FP32 routed-plus-shared accumulation through the standard EP exchange."""

    def forward(self, hidden_states: torch.Tensor, valid_tokens: int | None = None) -> torch.Tensor:
        tail = 0
        if valid_tokens is not None:
            tail = hidden_states.size(1) - valid_tokens
            hidden_states = hidden_states[:, :valid_tokens]
        probs, routing_map, indices = self.router(hidden_states)
        dispatcher = self.token_dispatcher
        tokens, probs = dispatcher.dispatch_preprocess(
            hidden_states, routing_map, probs, expert_indices=indices,
        )
        tokens, probs = dispatcher.token_dispatch(tokens, probs)
        tokens, counts, probs = dispatcher.dispatch_postprocess(tokens, probs)
        tokens, _ = self.experts(tokens, counts, probs)
        tokens = dispatcher.combine_preprocess(tokens)
        tokens = dispatcher.token_combine(tokens)
        routed = dispatcher.combine_postprocess(tokens.float())
        output = (routed + self.shared_experts(hidden_states)).to(hidden_states.dtype)
        return F.pad(output, (0, 0, 0, tail)) if tail else output


def replace_moe(
    original_module: DeepseekV41MoE,
    hf_config: DeepseekV41Config,
    ep_info: dict,
    **kwargs,
) -> DeepseekV41MoELayer:
    text = hf_config.text_config
    config = MoEConfig(**get_base_moe_config(
        text, ep_info["ep_size"],
        num_moe_experts=text.n_routed_experts,
        moe_router_topk_scaling_factor=text.routed_scaling_factor,
        moe_router_score_function=text.scoring_func,
        moe_router_pre_softmax=True,
        moe_router_enable_expert_bias=True,
        moe_swiglu_limit=[text.swiglu_limit] * text.num_hidden_layers,
        params_dtype=torch.float32,
    ))
    moe = DeepseekV41MoELayer(
        config=config,
        ep_group=ep_info["ep_group"],
        submodules=MoESubmodules(experts=ModuleSpec(module=DeepseekV41GroupedMLP)),
        layer_number=original_module.layer_idx,
    )
    moe.router = DeepseekV41Router(config, original_module)
    if original_module.gate.bias_vl is not None:
        moe.router.register_buffer("expert_bias_vl", original_module.gate.bias_vl.detach())
    moe.shared_experts = original_module.shared_experts
    return moe


# ---------------------------------------------------------------------------
# Decoder layer.
# ---------------------------------------------------------------------------


class DeepseekV41DecoderLayer(nn.Module):
    def __init__(self, text_config, layer_idx: int, vision_enabled: bool):
        super().__init__()
        self.layer_idx = layer_idx
        self.norm_eps = text_config.rms_norm_eps
        self.hc_mult = text_config.hc_mult
        self.is_kv_source = layer_idx in text_config.kv_source_layer_ids
        self.sequence_parallel = None

        self.attn = DeepseekV41Attention(text_config, layer_idx)
        self.ffn = DeepseekV41MoE(text_config, layer_idx, vision_enabled)
        self.attn_norm = DeepseekV41RMSNorm(text_config.hidden_size, self.norm_eps)
        self.ffn_norm = DeepseekV41RMSNorm(text_config.hidden_size, self.norm_eps)

        self.engram = None
        self.engram_hash_index = -1
        if layer_idx in text_config.engram_layer_ids:
            self.engram_hash_index = text_config.engram_layer_ids.index(layer_idx)
            self.engram = DeepseekV41Engram(text_config, self.engram_hash_index)

        hc_mult = self.hc_mult
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * text_config.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

        self.hc = DeepseekV41HyperConnections(
            hc_mult, text_config.hc_sinkhorn_iters, text_config.hc_eps, self.norm_eps
        )
        self.hc_post = HcPost()

    def publish_shared(
        self,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        compress_kv: Optional[torch.Tensor],
        index_k: Optional[torch.Tensor],
        topk_idxs: Optional[torch.Tensor],
        candidates: Optional[torch.Tensor],
        attention_mask: torch.Tensor,
        position_ids: torch.LongTensor,
    ):
        """Produce this kv source's shared slots OUTSIDE activation
        checkpointing.

        Returns the updated (compress_kv, index_k, topk_idxs, candidates)
        tuple; the caller threads it into the layer call as explicit
        arguments, so checkpointed recomputes replay against exactly these
        tensors and the cross-layer autograd graph stays alive. The caller
        must apply this layer's Engram before passing hidden_states here.
        """
        if not self.is_kv_source:
            return compress_kv, index_k, topk_idxs, candidates
        attn = self.attn
        attn._ensure_inv_freq(hidden_states.device)
        x = self.attn_norm(collapse_hc(hidden_states, pre_mix))
        global_x, global_positions = x, position_ids
        if self.sequence_parallel is not None and self.sequence_parallel.size > 1:
            global_x = self.sequence_parallel.gather(x)
            global_positions = packed.metadata_from_segments(attention_mask).position_ids
        latent = attn.compressor(global_x, attention_mask, global_positions)

        if latent.size(1) == 0:
            return latent, None, None, candidates
        inv_freq = attn.inv_freq_yarn
        _, block_positions = packed.packed_compress_kv_ids_and_positions(
            attention_mask, attn.compress_ratio, global_positions
        )
        compress_kv = _rope_tail(latent, inv_freq, block_positions, attn.rope_head_dim)
        if attn.indexer is not None and attn.indexer.owns_k:
            index_k = attn.indexer.compute_index_k(latent.detach(), inv_freq, block_positions)
        if attn.is_index_source:
            qr = attn.q_norm(attn.wq_a(x))
            topk, new_candidates = attn.indexer.score(
                x, qr, index_k, inv_freq, candidates, attention_mask, position_ids
            )
            if topk is not None:
                topk_idxs = topk
            if new_candidates is not None:
                candidates = new_candidates
        return compress_kv, index_k, topk_idxs, candidates

    def _hc_pre(self, hidden_states, fn, scale, base, pre_mix):
        """Compute the next mixes and collapse using the incoming delayed mix."""
        next_pre, post, comb = self.hc.mixes(hidden_states, fn, scale, base)
        return collapse_hc(hidden_states, pre_mix), post, comb, next_pre

    def forward(
        self,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        compress_kv: Optional[torch.Tensor],
        index_k: Optional[torch.Tensor],
        topk_idxs: Optional[torch.Tensor],
        candidates: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        sft_kl_supervised: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """Run the sublayers on the stream after this layer's Engram."""
        # Attention sublayer: mixes from the attention-entry stream, applied
        # to the ffn input; the attention input uses the incoming pre-mix
        # (the previous layer's ffn pre).
        residual = hidden_states
        hidden_states, attn_post, attn_comb, attn_pre = self._hc_pre(
            hidden_states, self.hc_attn_fn, self.hc_attn_scale,
            self.hc_attn_base, pre_mix,
        )
        hidden_states = self.attn_norm(hidden_states)
        attention = self.attn(
            hidden_states,
            compress_kv,
            index_k,
            topk_idxs,
            candidates,
            attention_mask,
            position_ids,
            sft_kl_supervised,
        )
        attn_output, new_topk = attention[:2]
        hidden_states = self.hc_post(attn_output, residual, attn_post, attn_comb)

        # FFN sublayer: the ffn pre-mix becomes the next layer's attention
        # input mix (returned to the caller).
        residual = hidden_states
        hidden_states, ffn_post, ffn_comb, ffn_pre = self._hc_pre(
            hidden_states, self.hc_ffn_fn, self.hc_ffn_scale,
            self.hc_ffn_base, attn_pre,
        )
        hidden_states = self.ffn_norm(hidden_states)
        if self.sequence_parallel is None:
            hidden_states = self.ffn(hidden_states)
        else:
            valid = attention_mask[:, self.sequence_parallel.span(hidden_states.size(1))].ne(0)
            hidden_states = self.ffn(hidden_states, valid_tokens=int(valid.sum()))
        hidden_states = self.hc_post(hidden_states, residual, ffn_post, ffn_comb)
        if sft_kl_supervised is not None:
            return hidden_states, ffn_pre, new_topk, attention[2]
        return hidden_states, ffn_pre, new_topk

    def init_weights(self, init_std: float):
        for norm in [self.attn_norm, self.ffn_norm]:
            nn.init.trunc_normal_(norm.weight, mean=1, std=0.02)
        self.attn.init_weights(init_std)
        self.ffn.init_weights(init_std)
        if self.engram is not None:
            self.engram.init_weights(init_std)
        for param in [
            self.hc_attn_fn,
            self.hc_attn_base,
            self.hc_attn_scale,
            self.hc_ffn_fn,
            self.hc_ffn_base,
            self.hc_ffn_scale,
        ]:
            nn.init.trunc_normal_(param, mean=0.0, std=0.02)


# ---------------------------------------------------------------------------
# Vision tower and aligner (parameter stubs).
#
# Phase 1 is text-only: no multimodal data path exists, so these modules
# carry weights only, for checkpoint exchange and the parameter-group and
# freeze bookkeeping in the model wrapper. Calling them hits the default
# nn.Module "missing forward" error. The full implementation lives in git
# history.
# ---------------------------------------------------------------------------


class DeepseekV41VisionAttention(nn.Module):
    def __init__(self, vision_config):
        super().__init__()
        self.n_heads = vision_config.num_attention_heads
        self.head_dim = vision_config.hidden_size // self.n_heads
        self.wqkv = nn.Linear(vision_config.hidden_size, 3 * vision_config.hidden_size)
        self.wo = nn.Linear(vision_config.hidden_size, vision_config.hidden_size)


class DeepseekV41VisionMLP(nn.Module):
    def __init__(self, vision_config):
        super().__init__()
        self.w1 = nn.Linear(
            vision_config.hidden_size, 2 * vision_config.intermediate_size, bias=False
        )
        self.w2 = nn.Linear(vision_config.intermediate_size, vision_config.hidden_size, bias=False)


class DeepseekV41VisionBlock(nn.Module):
    def __init__(self, vision_config):
        super().__init__()
        self.norm1 = DeepseekV41RMSNorm(vision_config.hidden_size)
        self.attn = DeepseekV41VisionAttention(vision_config)
        self.norm2 = DeepseekV41RMSNorm(vision_config.hidden_size)
        self.mlp = DeepseekV41VisionMLP(vision_config)


class _PatchEmbed(nn.Module):
    def __init__(self, vision_config):
        super().__init__()
        self.proj = nn.Linear(
            3 * vision_config.patch_size ** 2, vision_config.hidden_size
        )


class DeepseekV41VisionTower(nn.Module):
    """Parameter stub of the DeepSeek ViT tower (text-only phase 1)."""

    def __init__(self, vision_config):
        super().__init__()
        self.patch_embed = _PatchEmbed(vision_config)
        self.blocks = nn.ModuleList(
            [DeepseekV41VisionBlock(vision_config) for _ in range(vision_config.num_hidden_layers)]
        )
        self.norm = DeepseekV41RMSNorm(vision_config.hidden_size)


class DeepseekV41Aligner(nn.Module):
    """Parameter stub of the vision-text aligner (text-only phase 1)."""

    def __init__(self, vision_config, text_config):
        super().__init__()
        self.downsample_ratio = vision_config.downsample_ratio
        in_dim = vision_config.hidden_size * self.downsample_ratio ** 2
        self.w1 = nn.Linear(in_dim, text_config.hidden_size)
        self.w2 = nn.Linear(text_config.hidden_size, text_config.hidden_size)


# ---------------------------------------------------------------------------
# Model.
# ---------------------------------------------------------------------------


class DeepseekV41PreTrainedModel(PreTrainedModel):
    config_class = DeepseekV41Config
    base_model_prefix = ""  # checkpoint weights have no "model." prefix
    supports_gradient_checkpointing = True
    _no_split_modules = ["DeepseekV41DecoderLayer"]
    _skip_keys_device_placement = "past_key_values"

    def _init_weights(self, module):
        std = self.config.text_config.initializer_range
        if isinstance(module, DeepseekV41DecoderLayer):
            module.init_weights(std)
        elif isinstance(module, DeepseekV41Head):
            module.init_weights(std)
        elif isinstance(module, DeepseekV41Engram):
            module.init_weights(std)
        elif isinstance(module, DeepseekV41RMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)


class DeepseekV41ForCausalLM(DeepseekV41PreTrainedModel):
    """DeepSeek V4.1 for causal LM (flat layout, checkpoint-compatible)."""

    _tied_weights_keys = {"head.weight": "embed.weight"}

    def __init__(self, config: DeepseekV41Config):
        super().__init__(config)
        self.sequence_parallel = None
        # LLaMA-Factory reads this metadata even for training without generation.
        self.generation_config = GenerationConfig.from_model_config(config)
        text_config = config.text_config
        if text_config.train_engram and not engine_trainable_host_engram.get():
            raise NotImplementedError("Trainable Host Engram requires the TorchTurbo Engine.")
        if text_config.num_nextn_predict_layers > 0:
            raise NotImplementedError(
                "DeepSeek V4.1 Native training does not support MTP layers."
            )
        if len(text_config.compress_ratios) != text_config.num_hidden_layers:
            raise ValueError("compress_ratios must contain one ratio per decoder layer.")
        if len(text_config.engram_layer_ids) != len(text_config.engram_num_embeddings):
            raise ValueError("Every Engram layer must have a corresponding table size.")
        if not math.isfinite(text_config.gate_temp) or text_config.gate_temp <= 0:
            raise ValueError("DeepSeek V4.1 gate_temp must be finite and positive.")
        if text_config.scoring_func not in {"softmax", "sigmoid", "sqrtsoftplus"}:
            raise ValueError(f"Unsupported DeepSeek V4.1 router score: {text_config.scoring_func!r}.")
        if text_config.n_shared_experts != 1:
            raise ValueError("DeepSeek V4.1 requires exactly one shared expert.")
        self.vocab_size = text_config.vocab_size
        self.padding_idx = config.pad_token_id

        self.embed = nn.Embedding(
            text_config.vocab_size, text_config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [
                DeepseekV41DecoderLayer(text_config, i, config.vision_enabled)
                for i in range(text_config.num_hidden_layers)
            ]
        )
        self.norm = DeepseekV41RMSNorm(text_config.hidden_size, eps=text_config.rms_norm_eps)
        self.head = DeepseekV41Head(text_config)

        if config.vision_enabled:
            self.vision = DeepseekV41VisionTower(config.vision_config)
            self.aligner = DeepseekV41Aligner(config.vision_config, text_config)
            self.image_start = nn.Parameter(torch.empty(text_config.hidden_size))
            self.image_end = nn.Parameter(torch.empty(text_config.hidden_size))
            self.image_newline = nn.Parameter(torch.empty(text_config.hidden_size))

        self.engram_hash = (
            NgramHashState(config, text_config)
            if text_config.engram_layer_ids
            else None
        )

        self.gradient_checkpointing = False
        self.post_init()
        self._freeze_fixed_parameters()

    def _freeze_fixed_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, DeepseekV41Indexer) and not self.config.text_config.indexer_kl_loss_coeff:
                module.requires_grad_(False)
            elif isinstance(module, DeepseekV41Engram) and not self.config.text_config.train_engram:
                module.embed.weight.requires_grad_(False)
            elif isinstance(module, DeepseekV41Gate):
                module.bias.requires_grad_(False)
                if module.bias_vl is not None:
                    module.bias_vl.requires_grad_(False)
        if self.config.vision_enabled:
            self.vision.requires_grad_(False)
            self.aligner.requires_grad_(False)
            for param in (self.image_start, self.image_end, self.image_newline):
                param.requires_grad_(False)

    @classmethod
    def from_pretrained(
        cls, *args: Any, **kwargs: Any,
    ) -> Self | tuple[Self, dict[str, Any]]:
        # Transformers may assign new Parameters during checkpoint loading.
        result = super().from_pretrained(*args, **kwargs)
        model = result[0] if isinstance(result, tuple) else result
        model._freeze_fixed_parameters()
        return result

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed = value

    def get_output_embeddings(self) -> nn.Module:
        return self.head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.head.weight = new_embeddings.weight

    def _compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(hidden_states).float())

    # LLaMA-Factory preserves generate methods with GenerationMixin in their qualified name.
    @wraps(GenerationMixin.generate)
    def generate(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError("DeepSeek V4.1 Native training does not support generation.")

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        sft_kl_supervised: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | tuple:
        """The packed metadata keys added by the engine (``cu_seqlens``,
        ``cu_seq_lens_q``/``k``, ``max_length_q``/``k``, ``max_seqlen``) are
        absorbed by ``**kwargs`` and unused here: the packed semantics live
        in ``attention_mask`` (sequence ids) and ``position_ids``."""
        return_dict = return_dict if return_dict is not None else self.config.return_dict
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        output_attentions = output_attentions if output_attentions is not None else False
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else False
        )
        kl_coeff = self.config.text_config.indexer_kl_loss_coeff
        if kl_coeff and self.training:
            if self.sequence_parallel is None or sft_kl_supervised is None or not return_dict:
                raise ValueError("Indexer KL training requires the packed Engine SFT input and dict output.")
        else:
            sft_kl_supervised = None

        if use_cache or past_key_values is not None or output_attentions:
            raise NotImplementedError(
                "DeepSeek V4.1 Native training does not support KV cache or attention outputs."
            )
        for key in (
            "pixel_values", "pixel_values_videos", "image_grid_thw",
            "video_grid_thw", "mm_token_type_ids",
        ):
            if kwargs.get(key) is not None:
                raise NotImplementedError("DeepSeek V4.1 supports text training only.")
        if position_ids is not None and position_ids.ndim != 2:
            raise ValueError("DeepSeek V4.1 requires two-dimensional text position IDs.")

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)
        batch_size, seq_length = inputs_embeds.shape[:2]

        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, seq_length), dtype=torch.long, device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = torch.arange(
                seq_length, dtype=torch.long, device=inputs_embeds.device
            ).unsqueeze(0).expand(batch_size, -1)

        if self.engram_hash is not None and input_ids is None:
            raise ValueError("input_ids is required when the model has engram layers")

        engram_hashes = None
        if self.engram_hash is not None:
            if self.sequence_parallel is None:
                engram_hashes = self.engram_hash(input_ids, attention_mask)
            else:
                global_ids = self.sequence_parallel.gather(input_ids)
                span = self.sequence_parallel.span(seq_length)
                engram_hashes = self.engram_hash(global_ids, attention_mask)[:, span]

        hc_mult = self.config.text_config.hc_mult
        hidden_states = inputs_embeds.unsqueeze(2).repeat(1, 1, hc_mult, 1)
        pre_mix = make_identity_pre_mix(hidden_states, hc_mult)

        all_hidden_states = () if output_hidden_states else None
        # CSA2 slots threaded explicitly: (compress_kv, index_k, topk,
        # candidates). kv sources refresh them in publish_shared (outside
        # any checkpoint); Reindex layers refresh topk via their return
        # value. Checkpointed layers receive the slots as arguments, so
        # recomputes replay against identical tensors.
        slots = (None, None, None, None)
        auxiliary_terms = []

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            # Engram precedes every attention branch, including shared KV
            # production outside the decoder checkpoint.
            if decoder_layer.engram is not None:
                hash_ids = engram_hashes[:, :, decoder_layer.engram_hash_index, :]
                hidden_states = decoder_layer.engram(hidden_states, hash_ids)

            if decoder_layer.is_kv_source:
                slots = decoder_layer.publish_shared(
                    hidden_states, pre_mix, *slots, attention_mask, position_ids
                )
            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    pre_mix,
                    *slots,
                    attention_mask,
                    position_ids,
                    sft_kl_supervised,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    pre_mix,
                    *slots,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    sft_kl_supervised=sft_kl_supervised,
                )
            hidden_states, pre_mix, new_topk = layer_outputs[:3]
            if sft_kl_supervised is not None and layer_outputs[3] is not None:
                auxiliary_terms.append(layer_outputs[3])
            if new_topk is not None:
                slots = (slots[0], slots[1], new_topk, slots[3])

        # Final collapse with the last layer's ffn pre-mix (delayed HC), then
        # norm + fp32 projection.
        hidden_states = collapse_hc(hidden_states, pre_mix)
        logits = self._compute_logits(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            valid = (attention_mask[..., 1:] == attention_mask[..., :-1]) & (
                attention_mask[..., 1:] > 0
            )
            shift_labels = labels[..., 1:].masked_fill(~valid, -100)
            loss = F.cross_entropy(
                shift_logits.reshape(-1, self.vocab_size),
                shift_labels.reshape(-1),
                reduction="sum",
            ) / shift_labels.ne(-100).sum().clamp_min(1)

        if not return_dict:
            output = (logits,)
            if output_hidden_states:
                output += (all_hidden_states,)
            return ((loss,) + output) if loss is not None else output

        outputs = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=all_hidden_states,
            attentions=None,
        )
        if auxiliary_terms:
            auxiliary_sum = torch.stack(auxiliary_terms).sum() * kl_coeff
            if self.sequence_parallel.size > 1:
                # Match the differentiable SP sum used for the main token loss.
                auxiliary_sum = torch.distributed.nn.all_reduce(
                    auxiliary_sum, op=torch.distributed.ReduceOp.SUM, group=self.sequence_parallel.group,
                )
            outputs.sft_auxiliary_loss_sum = auxiliary_sum
        return outputs
