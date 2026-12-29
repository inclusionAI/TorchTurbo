"""Packed sample, compression block and query metadata for DeepSeek V4.1."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import accumulate, pairwise

import torch
import torch.nn.functional as F

from ...utils.flash_attn_utils import cu_seqlens_to_segment_ids
from ...utils.functools import cache


@cache
def _cpu_boundaries(cu: torch.Tensor) -> torch.Tensor:
    """Share one host copy between input validation and attention layouts."""
    return cu.cpu()


def segment_positions(segments: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Restart positions at every sample boundary in each token row."""
    starts = F.pad(segments[:, 1:] != segments[:, :-1], (1, 0), value=True)
    offsets = torch.where(starts, tokens, 0).cummax(dim=1).values
    return tokens - offsets


@cache
def _packed_compress_block_metadata(
    attention_mask: torch.Tensor,
    ratio: int,
    position_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-row metadata for complete packed compression blocks."""
    bsz, seqlen = attention_mask.shape
    capacity = seqlen // ratio
    if capacity == 0:
        empty = attention_mask.new_empty((bsz, 0))
        empty_positions = position_ids.new_empty((bsz, 0))
        empty_starts = attention_mask.new_empty((bsz, 0), dtype=torch.long)
        empty_valid = torch.empty(
            (bsz, 0), dtype=torch.bool, device=attention_mask.device
        )
        return empty, empty_positions, empty_starts, empty_valid

    token_positions = torch.arange(seqlen, device=attention_mask.device).view(1, -1)
    positions = segment_positions(attention_mask, token_positions)
    block_end_ids = torch.cat(
        (
            attention_mask[:, ratio - 1 :],
            attention_mask.new_zeros((bsz, ratio - 1)),
        ),
        dim=1,
    )
    block_candidates = (
        (attention_mask > 0)
        & (positions.remainder(ratio) == 0)
        & (block_end_ids == attention_mask)
    )

    block_slots = (block_candidates.cumsum(dim=1) - 1).clamp_(
        min=0, max=capacity - 1
    )
    block_ids = attention_mask.new_zeros((bsz, capacity)).scatter_add_(
        1,
        block_slots,
        torch.where(block_candidates, attention_mask, 0),
    )
    block_valid = block_ids > 0
    block_positions = position_ids.new_zeros((bsz, capacity)).scatter_add_(
        1,
        block_slots,
        torch.where(block_candidates, position_ids, 0),
    )
    block_starts = attention_mask.new_zeros(
        (bsz, capacity), dtype=torch.long
    ).scatter_add_(
        1,
        block_slots,
        torch.where(block_candidates, token_positions, 0),
    )

    max_blocks = int(block_valid.sum(dim=1).max().item())
    return (
        block_ids[:, :max_blocks],
        block_positions[:, :max_blocks],
        block_starts[:, :max_blocks],
        block_valid[:, :max_blocks],
    )


def packed_compress_kv_ids_and_positions(
    attention_mask: torch.Tensor,
    ratio: int,
    position_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_ids, block_positions, _, _ = _packed_compress_block_metadata(
        attention_mask, ratio, position_ids
    )
    return block_ids, block_positions


def packed_compress_mask(
    attention_mask: torch.Tensor,
    compress_kv_ids: torch.Tensor,
    compress_pos: torch.Tensor,
    ratio: int,
    position_ids: torch.LongTensor,
) -> torch.Tensor:
    current_ids = attention_mask.unsqueeze(-1)
    next_block_pos = ((position_ids.unsqueeze(-1) + 1) // ratio) * ratio
    return (compress_pos >= next_block_pos) | (compress_kv_ids != current_ids)


def _segment_spans(
    row: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    change = torch.nonzero(row[1:] != row[:-1]).flatten() + 1
    boundaries = torch.cat(
        [
            row.new_zeros(1, dtype=torch.long),
            change,
            row.new_tensor([row.numel()], dtype=torch.long),
        ]
    )
    starts, ends = boundaries[:-1], boundaries[1:]
    ids = row[starts]
    positive = ids > 0
    return starts[positive], ends[positive], ids[positive]


@dataclass(frozen=True)
class PackedQueryShard:
    token_slice: slice
    segment_ids: torch.Tensor
    position_ids: torch.Tensor


@dataclass(frozen=True)
class PackedAttentionMetadata:
    """Forward-local metadata. Global boundaries exclude the alignment tail."""

    cu_seqlens: torch.Tensor | None
    segment_ids: torch.Tensor
    position_ids: torch.Tensor
    query_start: int = 0
    _blocks: dict[int, list[int]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _positions: dict[int, torch.Tensor] = field(default_factory=dict, init=False, repr=False, compare=False)

    def query_span(self, width: int) -> slice:
        """Locate contiguous query rows in the full packed row."""
        return slice(self.query_start, self.query_start + width)

    def local_queries(self, width: int) -> PackedQueryShard:
        """Read local metadata without changing the shared global boundaries."""
        rows = self.query_span(width)
        return PackedQueryShard(rows, self.segment_ids[:, rows], self.position_ids[:, rows])

    @classmethod
    @cache
    def from_boundaries(cls, cu_seqlens: torch.Tensor, width: int) -> "PackedAttentionMetadata":
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype != torch.int32:
            raise ValueError("Packed boundaries must be one-dimensional int32 tensors with at least two entries.")
        bounds = _cpu_boundaries(cu_seqlens)
        # Compare offsets directly to avoid int32 overflow on invalid boundaries.
        if bounds[0] != 0 or torch.any(bounds[1:] <= bounds[:-1]):
            raise ValueError("Packed boundaries must start at zero and increase.")
        if bounds[-1] > width:
            raise ValueError("Packed boundaries must fit within the token row.")
        segments = cu_seqlens_to_segment_ids(cu_seqlens, width)
        tokens = torch.arange(width, device=cu_seqlens.device)
        positions = tokens - cu_seqlens[(segments - 1).clamp_min(0)]
        return cls(cu_seqlens, segments, positions.masked_fill(segments == 0, 0))

    @cached_property
    def layout_source(self) -> "PackedAttentionMetadata":
        """One snapshot for all layout builders, without a cycle back to their caches."""
        return replace(self)

    @cached_property
    def cpu_cu_seqlens(self) -> torch.Tensor:
        return _cpu_boundaries(self.cu_seqlens)

    @cached_property
    def sample_bounds(self) -> list[int]:
        return self.cpu_cu_seqlens.tolist()

    def block_bounds(self, ratio: int) -> list[int]:
        if ratio < 1:
            raise ValueError("The compression ratio must be positive.")
        if ratio not in self._blocks:
            lengths = ((end - begin) // ratio for begin, end in pairwise(self.sample_bounds))
            self._blocks[ratio] = list(accumulate(lengths, initial=0))
        return self._blocks[ratio]

    def block_positions(self, ratio: int) -> torch.Tensor:
        """Return RoPE positions of complete blocks, restarting at each packed sample."""
        if self.cu_seqlens is None:
            return packed_compress_kv_ids_and_positions(self.segment_ids, ratio, self.position_ids)[1]
        if ratio not in self._positions:
            bounds = self.layout_source.block_bounds(ratio)
            if ratio == 1:
                self._positions[ratio] = self.position_ids[:, :bounds[-1]]
            else:
                # Samples without a complete block contribute no start to the sorted boundaries.
                starts = self.position_ids.new_tensor([a for a, b in pairwise(bounds) if a < b])
                blocks = torch.arange(bounds[-1], device=starts.device)
                sample = torch.bucketize(blocks, starts[1:], right=True)
                self._positions[ratio] = ((blocks - starts[sample]) * ratio).unsqueeze(0)
        return self._positions[ratio]


def prepare_metadata(
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    cu_seq_lens_q: torch.Tensor | None,
) -> PackedAttentionMetadata:
    """Prepare packed metadata for one forward."""
    batch, width = embeddings.shape[:2]
    if cu_seq_lens_q is not None:
        return replace(PackedAttentionMetadata.from_boundaries(cu_seq_lens_q, width))
    if attention_mask is None:
        attention_mask = embeddings.new_ones((batch, width), dtype=torch.long)
    if position_ids is None:
        tokens = torch.arange(width, device=embeddings.device).view(1, -1)
        position_ids = segment_positions(attention_mask, tokens).masked_fill(attention_mask == 0, 0)
    return PackedAttentionMetadata(None, attention_mask, position_ids)
