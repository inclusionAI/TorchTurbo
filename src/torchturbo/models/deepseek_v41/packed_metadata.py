"""Packed sample, compression block and query metadata for DeepSeek V4.1."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from itertools import accumulate, pairwise
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.utils.weak import WeakTensorKeyDictionary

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


class IndexerLayout(NamedTuple):
    """Per-sample local query spans and the complete key prefixes they can see."""

    query_runs: list[slice]
    key_span: slice
    key_offsets: torch.Tensor
    visible: torch.Tensor
    max_query: int
    max_key: int
    query_cu: torch.Tensor
    key_cu: torch.Tensor
    residuals: torch.Tensor | None
    block_count: int

    def storage_offset(self, rows: int) -> int:
        """Map global block IDs to either full or shard-visible key storage."""
        if rows == self.block_count:
            return 0
        if rows != self.key_span.stop - self.key_span.start:
            raise ValueError("Expected the global or shard-visible complete blocks.")
        return self.key_span.start

    def compact(self, keys: torch.Tensor) -> torch.Tensor:
        """Keep only visible blocks alive across decoder checkpoints."""
        if self.key_span.stop - self.key_span.start == self.block_count:
            return keys
        # A contiguous slice can still retain the whole storage. Clone even
        # an empty slice so the original collective stays in the backward graph.
        return keys[:, self.key_span].clone()


class _BlockVisibility(NamedTuple):
    first: torch.Tensor
    stop: torch.Tensor
    count: torch.Tensor


class _CheckedSelection(NamedTuple):
    bounds: list[int]
    counts_by_row: list[list[int]] | None = None


class _SelectionEntry(NamedTuple):
    version: int
    ratio: int
    result: _CheckedSelection


class _AttentionPart(NamedTuple):
    query: slice
    original: slice
    compressed: slice | None
    packed_rows: slice | None
    residual: int


class SparseAttentionGroup(NamedTuple):
    query_runs: list[slice]
    originals: list[slice]
    blocks: list[slice]
    indices: torch.Tensor | None
    residuals: torch.Tensor | None
    query_cu: torch.Tensor
    original_cu: torch.Tensor
    compressed_cu: torch.Tensor | None


class SparseAttentionLayout(NamedTuple):
    groups: list[SparseAttentionGroup]
    block_count: int

    def with_indices(self, indices: torch.Tensor | None) -> "SparseAttentionLayout":
        # Regular selections have one compressed group covering all packed Indexer rows.
        groups = [group._replace(indices=indices) if group.blocks else group for group in self.groups]
        return SparseAttentionLayout(groups, self.block_count)


def _selection_chunks(values: list[int]) -> Iterator[tuple[int, int, int]]:
    start = 0
    for stop in range(1, len(values) + 1):
        if stop == len(values) or values[stop] != values[start]:
            yield start, stop, values[start]
            start = stop


def _cumulative(spans: list[slice], cu: torch.Tensor) -> torch.Tensor:
    lengths = (span.stop - span.start for span in spans)
    return cu.new_tensor(list(accumulate(lengths, initial=0)))


def _max_length(spans: list[slice]) -> int:
    return max((span.stop - span.start for span in spans), default=0)


def _merge_adjacent(spans: list[slice]) -> list[slice]:
    """Merge consecutive storage ranges without changing kernel sample boundaries."""
    runs = []
    for span in spans:
        if runs and runs[-1].stop == span.start:
            runs[-1] = slice(runs[-1].start, span.stop)
        else:
            runs.append(span)
    return runs


def pack_rows(tensor: torch.Tensor, runs: list[slice], *, offset: int = 0) -> torch.Tensor:
    """Pack disjoint query or KV runs, keeping a view for a contiguous span."""
    if not runs:
        return tensor[0, :0]
    if offset:
        runs = [slice(run.start - offset, run.stop - offset) for run in runs]
    if len(runs) == 1:
        return tensor[0, runs[0]]
    return torch.cat([tensor[0, rows] for rows in runs])


# Bound the temporary int64 sort permutation to 8 MiB for long shards.
_SORT_ELEMENTS = 1 << 20


def _sort_mla_indices(indices: torch.Tensor, layout: IndexerLayout) -> torch.Tensor:
    """Write sorted, sample-relative slots directly into packed MLA storage."""
    rows, topk = layout.key_offsets.size(0), indices.size(-1)
    result = indices.new_empty((rows, topk), dtype=torch.int32)
    chunk_rows = max(1, _SORT_ELEMENTS // max(1, topk))
    permutation = indices.new_empty((min(rows, chunk_rows), topk), dtype=torch.int64)
    start = 0
    for run in layout.query_runs:
        for selected in indices[0, run].split(chunk_rows):
            stop = start + selected.size(0)
            relative = selected.int() - layout.key_offsets[start:stop]
            # Move unused slots to the tail without changing the original KL order.
            relative.masked_fill_(relative < 0, layout.block_count)
            output = result[start:stop]
            torch.sort(relative, dim=-1, out=(output, permutation[:selected.size(0)]))
            output.masked_fill_(output == layout.block_count, -1)
            start = stop
    return result.unsqueeze(1)


def _pack_group(
    parts: list[_AttentionPart], cu: torch.Tensor, indices: torch.Tensor | None, topk: int,
) -> SparseAttentionGroup:
    queries = [part.query for part in parts]
    originals = [part.original for part in parts]
    blocks = [part.compressed for part in parts if part.compressed is not None]
    picks = None
    if topk:
        # Only irregular samples can leave gaps in the packed slot storage.
        runs = _merge_adjacent([part.packed_rows for part in parts])
        pieces = [indices[run, :, :topk] for run in runs]
        picks = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    return SparseAttentionGroup(
        _merge_adjacent(queries), _merge_adjacent(originals), _merge_adjacent(blocks),
        picks,
        cu.new_tensor([part.residual for part in parts]) if blocks else None,
        _cumulative(queries, cu), _cumulative(originals, cu), _cumulative(blocks, cu) if blocks else None,
    )


@dataclass(frozen=True)
class PackedAttentionMetadata:
    """Forward-local metadata. Global boundaries exclude the alignment tail."""

    cu_seqlens: torch.Tensor | None
    segment_ids: torch.Tensor
    position_ids: torch.Tensor
    query_start: int = 0
    shard_width: int | None = None
    _blocks: dict[int, list[int]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _positions: dict[int, torch.Tensor] = field(default_factory=dict, init=False, repr=False, compare=False)
    _parts: dict[tuple[int, int], list[_AttentionPart]] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )
    _visibility: dict[tuple[int, int, int], _BlockVisibility] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    def query_span(self, width: int) -> slice:
        """Locate contiguous query rows in the full packed row."""
        return slice(self.query_start, self.query_start + width)

    def window_span(self, history: int | None = None) -> slice:
        """Global rows stored in the original KV buffer for this SP shard."""
        if self.shard_width is None:
            return slice(0, self.segment_ids.size(1))
        parts = self.layout_source._sample_parts(self.shard_width, 0)
        if not parts:
            return slice(self.query_start, self.query_start)
        return slice(self._window_start(parts[0], history), parts[-1].original.stop)

    def _window_start(self, first: _AttentionPart, history: int | None) -> int:
        # Only the first sample can start before this shard. Compressed MLA
        # needs its original start, while SWA needs at most one left halo.
        begin = first.original.start
        return begin if history is None else max(begin, self.query_start - history)

    def window_offset(self, kv_width: int, query_width: int, history: int | None = None) -> int:
        """Map global MLA and KL positions to either compact or global KV storage."""
        if kv_width in (self.segment_ids.size(1), self.query_start + query_width):
            return 0
        span = self.window_span(history)
        if kv_width != span.stop - span.start:
            raise ValueError("Original KV must match the packed row, query prefix or local sample span.")
        return span.start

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

    @cached_property
    def sparse_layout(self) -> Callable[..., SparseAttentionLayout]:
        build = self.layout_source._build_sparse_layout
        indexer_layout = self.indexer_layout
        validate = self.validate_selection
        source = self.layout_source

        @cache
        def window(width: int, history: int | None) -> SparseAttentionLayout:
            parts = source._sample_parts(width, 0)
            if not parts:
                return SparseAttentionLayout([], 0)
            first = parts[0]
            start = source._window_start(first, history)
            if start != first.original.start:
                parts = parts.copy()
                parts[0] = first._replace(original=slice(start, first.original.stop))
            return SparseAttentionLayout([_pack_group(parts, source.cu_seqlens, None, 0)], 0)

        regular: dict[tuple[int, int], SparseAttentionLayout] = {}

        @cache
        def compressed(width: int, ratio: int, indices: torch.Tensor) -> SparseAttentionLayout:
            selection = validate(width, indices, ratio)
            relative = _sort_mla_indices(indices, indexer_layout(width, ratio))
            # Empty and irregular slots have different groups from a regular compressed layout.
            if indices.size(-1) == 0 or selection.counts_by_row is not None:
                return build(width, ratio, relative, selection)
            key = (width, ratio)
            if key in regular:
                return regular[key].with_indices(relative)
            layout = build(width, ratio, relative, selection)
            # Retain only geometry across Indexer layers, never an earlier layer's TopK.
            regular[key] = layout.with_indices(None)
            return layout

        def layout(
            width: int, ratio: int, indices: torch.Tensor | None, history: int | None = None,
        ) -> SparseAttentionLayout:
            if indices is None:
                return window(width, history)
            return compressed(width, ratio, indices)

        return layout

    @cached_property
    def _first_sample(self) -> int:
        return bisect_right(self.sample_bounds, self.query_start) - 1

    def _sample_parts(self, width: int, ratio: int) -> list[_AttentionPart]:
        """Build local sample intersections once, then attach per-ratio block ranges."""
        key = (width, ratio)
        if key in self._parts:
            return self._parts[key]

        parts = []
        if ratio == 0:
            span = self.query_span(width)
            bounds = self.sample_bounds
            stop = bisect_left(bounds, min(span.stop, bounds[-1]))
            for sample in range(self._first_sample, stop):
                begin, end = bounds[sample], min(bounds[sample + 1], span.stop)
                query = slice(max(0, begin - span.start), end - span.start)
                parts.append(_AttentionPart(query, slice(begin, end), None, None, 0))
        else:
            bounds = self.block_bounds(ratio)
            packed_rows = 0
            for sample, part in enumerate(self._sample_parts(width, 0), self._first_sample):
                count, residual = divmod(part.original.stop - part.original.start, ratio)
                if not count:
                    parts.append(part)
                    continue
                blocks = slice(bounds[sample], bounds[sample] + count)
                rows = slice(packed_rows, packed_rows + part.query.stop - part.query.start)
                parts.append(_AttentionPart(part.query, part.original, blocks, rows, residual))
                packed_rows = rows.stop
        self._parts[key] = parts
        return parts

    def _build_sparse_layout(
        self, width: int, ratio: int, indices: torch.Tensor | None, selection: _CheckedSelection,
    ) -> SparseAttentionLayout:
        bounds, counts_by_row = selection
        groups: dict[int, list[_AttentionPart]] = defaultdict(list)
        irregular_parts = []
        slots = indices.size(-1) if indices is not None else 0
        for part in self._sample_parts(width, ratio if slots else 0):
            if part.compressed is None:
                groups[0].append(part)
                continue
            query = part.query
            if counts_by_row is None or counts_by_row[0][query] == counts_by_row[1][query]:
                groups[slots].append(part)
                continue

            # Irregular chunks share overlapping KV prefixes, so keep each as a view.
            begin = part.original.start
            for offset, stop, topk in _selection_chunks(counts_by_row[0][query]):
                end = self.query_start + query.start + stop
                count, residual = divmod(end - begin, ratio)
                block_start = part.compressed.start
                packed_start = part.packed_rows.start
                chunk = _AttentionPart(
                    slice(query.start + offset, query.start + stop), slice(begin, end),
                    slice(block_start, block_start + count) if topk else None,
                    slice(packed_start + offset, packed_start + stop) if topk else None,
                    residual if topk else 0,
                )
                irregular_parts.append((topk, [chunk]))

        packed = [
            _pack_group(parts, self.cu_seqlens, indices, topk)
            for topk, parts in (*groups.items(), *irregular_parts)
        ]
        return SparseAttentionLayout(packed, bounds[-1])

    @cached_property
    def indexer_layout(self) -> Callable[[int, int], IndexerLayout]:
        # Cache only geometry. KL must repack projections with autograd enabled.
        return lru_cache(maxsize=None)(self.layout_source._build_indexer_layout)

    def _block_visibility(self, shard: PackedQueryShard, ratio: int) -> _BlockVisibility:
        """Share causal bounds between Indexer selection and global slot validation."""
        key = (shard.token_slice.start, shard.token_slice.stop, ratio)
        if key not in self._visibility:
            sample = (shard.segment_ids - 1).clamp_min(0)
            first = self.cu_seqlens.new_tensor(self.block_bounds(ratio))[sample]
            count = ((shard.position_ids + 1) // ratio).int()
            count.masked_fill_(shard.segment_ids == 0, 0)
            self._visibility[key] = _BlockVisibility(first, first + count, count)
        return self._visibility[key]

    def _build_indexer_layout(self, width: int, ratio: int) -> IndexerLayout:
        parts = [part for part in self._sample_parts(width, ratio) if part.compressed is not None]
        queries = [part.query for part in parts]
        keys = [part.compressed for part in parts]
        residuals = [part.residual for part in parts]
        runs = _merge_adjacent(queries)
        visibility = self._block_visibility(self.local_queries(width), ratio)
        # A contiguous Q shard includes all middle samples. Incomplete
        # samples contribute no blocks, so the visible keys form one interval.
        key_span = slice(keys[0].start, keys[-1].stop) if keys else slice(0, 0)
        return IndexerLayout(
            runs, key_span,
            pack_rows(visibility.first, runs).unsqueeze(-1), pack_rows(visibility.count, runs).unsqueeze(-1),
            _max_length(queries), _max_length(keys),
            _cumulative(queries, self.cu_seqlens), _cumulative(keys, self.cu_seqlens),
            self.cu_seqlens.new_tensor(residuals) if ratio > 1 else None, self.block_bounds(ratio)[-1],
        )

    @cached_property
    def _selections(self) -> WeakTensorKeyDictionary:
        # Checkpoint replay visits earlier source groups in reverse order. Keep their
        # row checks only while the original TopK tensors are alive, never sorted copies.
        return WeakTensorKeyDictionary()

    def record_indexer_selection(self, indices: torch.Tensor, ratio: int, valid: torch.Tensor | None) -> None:
        """Reuse the fused Indexer's causal mask before it is discarded."""
        if indices.is_inference():
            return
        bounds = self.layout_source.block_bounds(ratio)
        counts = self._irregular_counts(indices.size(1), indices.size(-1), ratio, valid) if valid is not None else None
        self._selections[indices] = _SelectionEntry(indices._version, ratio, _CheckedSelection(bounds, counts))

    def _irregular_counts(
        self, width: int, topk: int, ratio: int, valid: torch.Tensor,
    ) -> list[list[int]] | None:
        layout = self.indexer_layout(width, ratio)
        counts = valid.sum(-1, dtype=torch.int32)
        expected = layout.visible[:, 0].clamp_max(topk)
        if torch.equal(counts, expected):
            return None
        # Restore gaps only for irregular selections, after moving row counts to the host.
        packed = torch.stack((counts, expected)).tolist()
        counts_by_row = [[0] * width, [0] * width]
        for part in self.layout_source._sample_parts(width, ratio):
            if part.packed_rows is not None:
                for full, values in zip(counts_by_row, packed, strict=True):
                    full[part.query] = values[part.packed_rows]
        return counts_by_row

    @cached_property
    def validate_selection(self) -> Callable[[int, torch.Tensor, int], _CheckedSelection]:
        metadata = self.layout_source
        selections = self._selections

        def validate(width: int, indices: torch.Tensor, ratio: int) -> _CheckedSelection:
            entry = selections.get(indices)
            if (
                entry is not None and indices._version == entry.version
                and ratio == entry.ratio and width == indices.size(1)
            ):
                return entry.result
            result = metadata.check_compressed_indices(metadata.local_queries(width), indices, ratio)
            if not indices.is_inference():
                selections[indices] = _SelectionEntry(indices._version, ratio, result)
            return result

        return validate

    def check_compressed_indices(
        self, shard: PackedQueryShard, indices: torch.Tensor, ratio: int,
    ) -> _CheckedSelection:
        """Validate global block IDs and identify rows with irregular selection counts."""
        if (
            indices.ndim != 3 or indices.shape[:2] != shard.segment_ids.shape
            or indices.device != self.segment_ids.device or indices.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Compressed indices must be integer [batch, queries, slots] on the metadata device.")
        bounds = self.block_bounds(ratio)
        out_of_range = ((indices < -1) | (indices >= bounds[-1])).any()
        visibility = self._block_visibility(shard, ratio)
        invisible = (indices < visibility.first.unsqueeze(-1)) | (indices >= visibility.stop.unsqueeze(-1))
        selected = indices >= 0
        invalid = (selected & invisible).any()
        counts = selected.sum(-1, dtype=torch.int32)
        expected = visibility.count.clamp_max(indices.size(-1))
        irregular = (counts != expected).any()

        # Read all three flags together. Only irregular MLA layouts need host-side row counts.
        bad_id, bad_query, needs_counts = torch.stack((out_of_range, invalid, irregular)).tolist()
        if bad_id:
            raise ValueError("Compressed indices must be in range or -1.")
        if bad_query:
            raise ValueError("Compressed selection is padded, cross-sample or noncausal.")
        counts_by_row = torch.stack((counts[0], expected[0])).tolist() if needs_counts else None
        return _CheckedSelection(bounds, counts_by_row)


def prepare_metadata(
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    cu_seq_lens_q: torch.Tensor | None,
    *,
    sp_size: int = 1,
    sp_rank: int = 0,
    require_boundaries: bool = False,
) -> PackedAttentionMetadata:
    """Use global sample boundaries and keep the query offset local to this forward."""
    batch, length = embeddings.shape[:2]
    width = length * sp_size
    if cu_seq_lens_q is not None:
        metadata = PackedAttentionMetadata.from_boundaries(cu_seq_lens_q, width)
    else:
        if attention_mask is None:
            attention_mask = embeddings.new_ones((batch, width), dtype=torch.long)
        if require_boundaries:
            metadata = metadata_from_segments(attention_mask)
        else:
            if position_ids is None:
                tokens = torch.arange(width, device=embeddings.device).view(1, -1)
                position_ids = segment_positions(attention_mask, tokens).masked_fill(attention_mask == 0, 0)
            return PackedAttentionMetadata(None, attention_mask, position_ids)
    if sp_size == 1:
        return replace(metadata)
    if not 0 <= sp_rank < sp_size or metadata.segment_ids.size(-1) != width:
        raise ValueError("Query shards require a valid SP rank and an aligned global token row.")
    return replace(metadata, query_start=sp_rank * length, shard_width=length)


def metadata_from_segments(segments: torch.Tensor) -> PackedAttentionMetadata:
    """Rebuild forward-local metadata from the validated packed input mask."""
    if segments.size(0) != 1:
        raise ValueError("Fused attention expects one packed token row.")
    ids, lengths = torch.unique_consecutive(segments[0], return_counts=True)
    if (ids[:-1] <= 0).any():
        raise ValueError("Fused attention only supports right padding.")
    lengths = lengths[ids > 0].to(torch.int32)
    cu = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    if lengths.numel() == 0:
        # The attention boundary accepts a physical placeholder row. Engine
        # SFT input validation still requires at least one packed sample.
        return PackedAttentionMetadata(cu, segments, torch.zeros_like(segments, dtype=torch.long))
    return PackedAttentionMetadata.from_boundaries(cu, segments.size(-1))
