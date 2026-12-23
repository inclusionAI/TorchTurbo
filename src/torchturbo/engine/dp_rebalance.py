"""Attention-aware per-step DP rebalance for packed datasets."""

from __future__ import annotations

import copy
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from torch.utils.data import ConcatDataset, Subset

from ..logging import get_logger
from .args import string_to_bool

logger = get_logger(__name__)

__all__ = ["DPRebalanceConfig", "DPRebalancePolicy", "DPRebalancePlanner"]

_COST_MODELS = ("linear", "quadratic", "hybrid")


# ---------------------------------------------------------------------------
# Configuration and policy
# ---------------------------------------------------------------------------


@dataclass
class DPRebalanceConfig:
    """Configuration for attention-cost-aware DP rebalance.

    ``cost_model`` must name one of ``"linear"``, ``"quadratic"`` (default),
    or ``"hybrid"``.
    """

    enabled: bool = False
    cost_model: str = "quadratic"
    alpha: float = 1.0
    beta: float = 0.0
    gamma: float = 0.0
    capacity_margin: int = 1024

    def __post_init__(self) -> None:
        self.enabled = string_to_bool(self.enabled)
        cost_model = str(self.cost_model or "").strip().lower()
        if cost_model not in _COST_MODELS:
            raise ValueError(
                f"dp_rebalance.cost_model is required and must be one of "
                f"{_COST_MODELS}, got {self.cost_model!r}."
            )
        self.cost_model = cost_model
        self.capacity_margin = self._parse_nonnegative_int(
            self.capacity_margin, "capacity_margin"
        )
        self.alpha = self._parse_weight(self.alpha, "alpha", 1.0)
        self.beta = self._parse_weight(self.beta, "beta", 0.0)
        self.gamma = self._parse_weight(self.gamma, "gamma", 0.0)
        if (
            self.cost_model == "hybrid"
            and self.alpha == 0.0
            and self.beta == 0.0
            and self.gamma == 0.0
        ):
            raise ValueError(
                "dp_rebalance hybrid cost_model requires at least one positive "
                "weight among alpha, beta, and gamma."
            )

    @classmethod
    def from_value(cls, value: Any) -> DPRebalanceConfig:
        """Normalize a config object, mapping, or ``None`` into ``DPRebalanceConfig``."""
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if isinstance(value, Mapping):
            return cls(**dict(value))
        raise TypeError("dp_rebalance must be a dict or DPRebalanceConfig.")

    @staticmethod
    def _parse_nonnegative_int(value: Any, name: str) -> int:
        if isinstance(value, bool) or value is None:
            raise ValueError(f"dp_rebalance.{name} must be a non-negative integer, got {value!r}.")
        parsed = int(value)
        if parsed < 0:
            raise ValueError(f"dp_rebalance.{name} must be >= 0, got {parsed}.")
        return parsed

    @staticmethod
    def _parse_weight(value: Any, name: str, default: float) -> float:
        if value is None:
            return default
        if isinstance(value, bool):
            raise ValueError(f"dp_rebalance.{name} must be a finite number >= 0, got {value!r}.")
        parsed = float(value)
        if not math.isfinite(parsed) or parsed < 0.0:
            raise ValueError(f"dp_rebalance.{name} must be a finite number >= 0, got {parsed!r}.")
        return parsed


class DPRebalancePolicy(str, Enum):
    """Effective rebalancing strategy resolved by :class:`DPRebalancePlanner`."""

    NONE = "none"
    REASSIGN = "reassign"
    REPACK = "repack"


# ---------------------------------------------------------------------------
# DPRebalancePlanner
# ---------------------------------------------------------------------------


class DPRebalancePlanner:
    """Attention-aware per-epoch DP rebalance planner for packed datasets.

    Inspects the dataset once at construction time and resolves a
    :class:`DPRebalancePolicy`:

    - ``NONE``: ``dp_size == 1`` (single DP group; passthrough).
    - ``REPACK``: indexed packed dataset with source-row lengths under
      ``drop_last=True`` and ``allow_repack=True`` (re-packs segments per step
      window on a shallow dataset copy, then reassigns packs across DP ranks).
    - ``REASSIGN``: packed dataset that cannot be repacked in place (whole-pack
      LPT reassignment across DP ranks).
    """

    def __init__(
        self,
        config: DPRebalanceConfig,
        dataset: Any,
        *,
        dp_size: int,
        batch_size: int,
        rank_block: int,
        drop_last: bool = True,
        allow_repack: bool = True,
    ) -> None:
        if not config.enabled:
            raise ValueError(
                "DPRebalancePlanner must only be instantiated when dp_rebalance.enabled is True."
            )
        if dp_size <= 0:
            raise ValueError(f"dp_size must be positive, got {dp_size}.")

        self._dp_size = int(dp_size)
        self._batch_size = int(batch_size)
        self._rank_block = int(rank_block)
        self._dataset = dataset
        self._policy = DPRebalancePolicy.NONE
        self._scorer: _CostScorer | None = None
        self._base_scores: tuple[float, ...] = ()
        self._repacker: _WindowRepacker | None = None

        if self._dp_size == 1:
            logger.info_rank0("TorchTurbo dp rebalance skipped: dp_size=1 (policy=none).")
            return

        if self._batch_size <= 0 or self._rank_block <= 0:
            raise ValueError(
                f"batch_size and rank_block must be positive "
                f"(batch_size={self._batch_size}, rank_block={self._rank_block})."
            )
        if self._rank_block % self._batch_size != 0:
            raise ValueError(
                "DP rebalance requires rank_block to be divisible by batch_size "
                f"(rank_block={self._rank_block}, batch_size={self._batch_size})."
            )

        self._scorer = _CostScorer(config)
        meta = _DatasetInspector.inspect(dataset, self._scorer)
        self._base_scores = meta.pack_scores

        self._policy = self._resolve_policy(
            dataset,
            meta,
            config=config,
            drop_last=drop_last,
            allow_repack=allow_repack,
        )

    @property
    def policy(self) -> DPRebalancePolicy:
        """Resolved rebalance policy (``NONE``, ``REASSIGN``, or ``REPACK``)."""
        return self._policy

    @property
    def dataset(self) -> Any:
        """Dataset passed to the sampler and dataloader (shallow copy under ``REPACK``)."""
        return self._dataset

    def plan_epoch(self, streams: Sequence[Sequence[int]]) -> list[list[int]]:
        """Plan one full epoch across all DP streams.

        Resets repacked pack indices before planning so multi-epoch fallbacks
        never observe stale packs from a previous epoch.
        """
        if len(streams) != self._dp_size:
            raise ValueError(
                f"Expected {self._dp_size} DP streams, got {len(streams)}."
            )
        if self._policy is DPRebalancePolicy.NONE:
            return [list(stream) for stream in streams]

        num_samples = len(streams[0])
        if any(len(stream) != num_samples for stream in streams):
            raise ValueError("All DP streams must have the same length.")
        if num_samples % self._rank_block != 0:
            raise ValueError(
                f"DP stream length ({num_samples}) must be divisible by "
                f"rank_block ({self._rank_block})."
            )

        if self._repacker is not None:
            self._repacker.reset()

        start = time.perf_counter()
        before_sum = 0.0
        after_sum = 0.0
        before_max = 1.0
        after_max = 1.0
        planned_streams: list[list[int]] = [[] for _ in range(self._dp_size)]
        for offset in range(0, num_samples, self._rank_block):
            blocks = [
                stream[offset : offset + self._rank_block] for stream in streams
            ]
            b_sum, b_max = self._microstep_imbalance(blocks)
            planned = self._plan_step(blocks)
            after_scores = None
            if self._repacker is not None:
                assert self._scorer is not None
                window = [index for items in blocks for index in items]
                after_scores = self._repacker.current_scores(window, self._scorer)
            a_sum, a_max = self._microstep_imbalance(planned, after_scores)

            before_sum += b_sum
            after_sum += a_sum
            before_max = max(before_max, b_max)
            after_max = max(after_max, a_max)
            for rank, rank_items in enumerate(planned):
                planned_streams[rank].extend(rank_items)

        microsteps = num_samples // self._batch_size
        before_avg = before_sum / microsteps if microsteps else 1.0
        after_avg = after_sum / microsteps if microsteps else 1.0
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info_rank0(
            "TorchTurbo dp rebalance epoch planned (policy=%s, windows=%d, time=%.1fms): "
            "imbalance(max/mean) %.2fx -> %.2fx (max %.2fx -> %.2fx)",
            self._policy.value,
            num_samples // self._rank_block,
            elapsed_ms,
            before_avg,
            after_avg,
            before_max,
            after_max,
        )
        return planned_streams

    # -- Internal policy and per-step scheduling -----------------------------

    def _resolve_policy(
        self,
        dataset: Any,
        meta: _PackedDatasetMeta,
        *,
        config: DPRebalanceConfig,
        drop_last: bool,
        allow_repack: bool,
    ) -> DPRebalancePolicy:
        if meta.pack_index is not None and drop_last and allow_repack:
            capacity = meta.pack_index.capacity + config.capacity_margin
            self._repacker = _WindowRepacker(dataset, meta.pack_index, capacity)
            self._dataset = self._repacker.dataset
            logger.info_rank0(
                "TorchTurbo dp rebalance enabled: policy=repack "
                "(dataset=%s cost_model=%s items=%d dp_size=%d rank_block=%d "
                "batch_size=%d capacity_margin=%d)",
                meta.kind,
                config.cost_model,
                len(meta.pack_scores),
                self._dp_size,
                self._rank_block,
                self._batch_size,
                config.capacity_margin,
            )
            return DPRebalancePolicy.REPACK

        logger.info_rank0(
            "TorchTurbo dp rebalance enabled: policy=reassign "
            "(dataset=%s cost_model=%s items=%d dp_size=%d rank_block=%d "
            "batch_size=%d drop_last=%s allow_repack=%s)",
            meta.kind,
            config.cost_model,
            len(meta.pack_scores),
            self._dp_size,
            self._rank_block,
            self._batch_size,
            drop_last,
            allow_repack,
        )
        return DPRebalancePolicy.REASSIGN

    def _plan_step(self, blocks: Sequence[Sequence[int]]) -> list[list[int]]:
        """Plan one step window of shape ``[dp_size][rank_block]``."""
        reassigned = self._assign_window(blocks)
        if self._repacker is None:
            return reassigned

        assert self._scorer is not None
        window = [index for items in blocks for index in items]
        proposal = self._repacker.propose(window, self._scorer)
        if proposal is not None:
            repacked = self._assign_window(blocks, proposal.scores)
            reassigned_spread, reassigned_makespan = self._window_cost(reassigned)
            repacked_spread, repacked_makespan = self._window_cost(
                repacked, proposal.scores
            )
            if (
                repacked_spread <= reassigned_spread + 1e-12
                and repacked_makespan <= reassigned_makespan + 1e-12
            ):
                self._repacker.commit(proposal)
                return repacked

        return reassigned

    def _window_unit_costs(
        self,
        blocks: Sequence[Sequence[int]],
        scores: Mapping[int, float] | None,
    ) -> tuple[list[float], float]:
        """Compute per-rank microbatch unit costs and makespan."""
        unit_costs: list[float] = []
        makespan = 0.0
        for items in blocks:
            rank_load = 0.0
            for offset in range(0, self._rank_block, self._batch_size):
                total = 0.0
                for position in range(offset, offset + self._batch_size):
                    index = items[position]
                    if scores is not None and index in scores:
                        total += scores[index]
                    else:
                        total += self._base_scores[index]
                unit_costs.append(total)
                rank_load += total
            makespan = max(makespan, rank_load)
        return unit_costs, makespan

    def _window_cost(
        self,
        blocks: Sequence[Sequence[int]],
        scores: Mapping[int, float] | None = None,
    ) -> tuple[float, float]:
        """Return ``(worst_microstep_spread, makespan)`` for one window layout."""
        unit_costs, makespan = self._window_unit_costs(blocks, scores)
        ga = self._rank_block // self._batch_size
        spread = 0.0
        for step in range(ga):
            values = [unit_costs[rank * ga + step] for rank in range(self._dp_size)]
            spread = max(spread, max(values) - min(values))
        return spread, makespan

    def _microstep_imbalance(
        self,
        blocks: Sequence[Sequence[int]],
        scores: Mapping[int, float] | None = None,
    ) -> tuple[float, float]:
        """Return ``(sum_ratios, max_ratio)`` of ``max / mean`` across microsteps."""
        unit_costs, _ = self._window_unit_costs(blocks, scores)
        ga = self._rank_block // self._batch_size
        total_ratio = 0.0
        max_ratio = 1.0
        for step in range(ga):
            values = [unit_costs[rank * ga + step] for rank in range(self._dp_size)]
            mean = sum(values) / self._dp_size
            ratio = max(values) / mean if mean > 0.0 else 1.0
            total_ratio += ratio
            max_ratio = max(max_ratio, ratio)
        return total_ratio, max_ratio

    def _assign_window(
        self,
        blocks: Sequence[Sequence[int]],
        scores: Mapping[int, float] | None = None,
    ) -> list[list[int]]:
        """Reassign microbatch units across DP ranks via per-microstep LPT."""
        unit_costs, input_makespan = self._window_unit_costs(blocks, scores)
        dp_size = self._dp_size
        batch_size = self._batch_size
        ga = self._rank_block // batch_size

        order = sorted(
            range(len(unit_costs)), key=lambda unit: (-unit_costs[unit], unit)
        )
        assigned: list[list[int]] = [[] for _ in range(dp_size)]
        loads = [0.0] * dp_size
        for group_start in range(0, len(order), dp_size):
            ranks = sorted(range(dp_size), key=lambda rank: (loads[rank], rank))
            for offset, rank in enumerate(ranks):
                unit = order[group_start + offset]
                assigned[rank].append(unit)
                loads[rank] += unit_costs[unit]

        if max(loads) > input_makespan + 1e-12:
            return [list(items) for items in blocks]

        planned: list[list[int]] = []
        for rank_units in assigned:
            rank_items: list[int] = []
            for unit in rank_units:
                items = blocks[unit // ga]
                offset = (unit % ga) * batch_size
                rank_items.extend(items[offset : offset + batch_size])
            planned.append(rank_items)
        return planned


# ---------------------------------------------------------------------------
# Scoring, dataset inspection, and in-step repacking
# ---------------------------------------------------------------------------


class _CostScorer:
    """Additive per-segment cost scorer for ``linear``, ``quadratic``, and ``hybrid``."""

    def __init__(self, config: DPRebalanceConfig) -> None:
        self._name = config.cost_model
        self._alpha = config.alpha
        self._beta = config.beta
        self._gamma = config.gamma

    def score_segment(self, length: int) -> float:
        size = float(length)
        if self._name == "linear":
            return size
        if self._name == "quadratic":
            return size * size
        return self._alpha * (size * size) + self._beta * size + self._gamma


@dataclass(frozen=True)
class _PackIndex:
    """Pack-to-segment index table backing in-step repacking."""

    packs: list[list[int]]
    lengths: list[int]
    capacity: int


@dataclass(frozen=True)
class _PackedDatasetMeta:
    """Scheduling metadata extracted from a packed dataset."""

    kind: str
    pack_scores: tuple[float, ...]
    pack_index: _PackIndex | None = None


class _DatasetInspector:
    """Structural inspector for packed datasets."""

    @classmethod
    def inspect(cls, dataset: Any, scorer: _CostScorer) -> _PackedDatasetMeta:
        if isinstance(dataset, ConcatDataset):
            scores: list[float] = []
            for child in dataset.datasets:
                child_meta = cls.inspect(child, scorer)
                scores.extend(child_meta.pack_scores)
            return _PackedDatasetMeta(kind="concat", pack_scores=tuple(scores))
        if isinstance(dataset, Subset):
            inner = cls.inspect(dataset.dataset, scorer)
            scores = [inner.pack_scores[int(i)] for i in dataset.indices]
            return _PackedDatasetMeta(kind="subset", pack_scores=tuple(scores))

        if cls._is_indexed_packed(dataset):
            return cls._inspect_indexed(dataset, scorer)
        if cls._is_materialized_packed(dataset):
            return cls._inspect_materialized(dataset, scorer)

        raise ValueError(
            "DP rebalance is enabled, but dataset "
            f"{type(dataset).__name__!r} is not a recognized packed dataset "
            "(expected an indexed packed dataset with packed_idx or a "
            "materialized dataset with input_ids, labels, and packing_params)."
        )

    @staticmethod
    def _is_indexed_packed(dataset: Any) -> bool:
        packed_idx = getattr(dataset, "packed_idx", None)
        return isinstance(packed_idx, (list, tuple)) and (
            hasattr(dataset, "packing_length") or hasattr(dataset, "packed_length")
        )

    @staticmethod
    def _is_materialized_packed(dataset: Any) -> bool:
        features = getattr(dataset, "features", None)
        if not isinstance(features, Mapping):
            return False
        return {"input_ids", "labels", "packing_params"}.issubset(features.keys())

    @staticmethod
    def _normalize_length(value: Any) -> int:
        return int(sum(value)) if isinstance(value, (list, tuple)) else int(value)

    @classmethod
    def _extract_source_lengths(cls, dataset: Any) -> list[int] | None:
        source = getattr(dataset, "dataset", None)
        if source is None:
            return None
        raw = None
        if isinstance(source, Mapping):
            raw = source.get("lengths")
        elif hasattr(source, "column_names"):
            if "lengths" in source.column_names:
                raw = source["lengths"]
        elif hasattr(source, "features") and isinstance(source.features, Mapping):
            if "lengths" in source.features:
                raw = source["lengths"]
        elif hasattr(source, "lengths"):
            raw = source.lengths
        if raw is None:
            return None
        return [cls._normalize_length(entry) for entry in raw]

    @classmethod
    def _inspect_indexed(cls, dataset: Any, scorer: _CostScorer) -> _PackedDatasetMeta:
        packed_idx = dataset.packed_idx
        if len(packed_idx) != len(dataset):
            raise ValueError(
                f"packed_idx length ({len(packed_idx)}) does not match "
                f"dataset length ({len(dataset)})."
            )

        packed_length = getattr(dataset, "packed_length", None)
        capacity = int(getattr(dataset, "packing_length", 0) or 0)
        if capacity <= 0 and isinstance(packed_length, (list, tuple)) and packed_length:
            capacity = int(max(packed_length))
        if capacity <= 0:
            raise ValueError(
                "Indexed packed dataset must define a positive packing_length "
                "or non-empty positive packed_length."
            )

        source_lengths = cls._extract_source_lengths(dataset)
        if source_lengths is not None:
            packs: list[list[int]] = []
            scores: list[float] = []
            seen: set[int] = set()
            num_rows = len(source_lengths)
            for pack_idx, raw_pack in enumerate(packed_idx):
                if not raw_pack:
                    raise ValueError(f"Empty pack at index {pack_idx}.")
                members: list[int] = []
                pack_score = 0.0
                for raw_row in raw_pack:
                    row = int(raw_row)
                    if row < 0 or row >= num_rows:
                        raise ValueError(
                            f"Source row index {row} in pack {pack_idx} is out of "
                            f"range [0, {num_rows})."
                        )
                    size = source_lengths[row]
                    if size <= 0:
                        raise ValueError(
                            f"Source row {row} must have positive length, got {size}."
                        )
                    if row in seen:
                        raise ValueError(
                            f"Duplicate source row reference {row} in packed_idx."
                        )
                    seen.add(row)
                    members.append(row)
                    pack_score += scorer.score_segment(size)
                packs.append(members)
                scores.append(pack_score)
            return _PackedDatasetMeta(
                kind="indexed",
                pack_scores=tuple(scores),
                pack_index=_PackIndex(
                    packs=packs, lengths=source_lengths, capacity=capacity
                ),
            )

        if not isinstance(packed_length, (list, tuple)) or len(packed_length) != len(
            packed_idx
        ):
            raise ValueError(
                "Indexed packed dataset without source lengths must provide a "
                "packed_length sequence matching packed_idx."
            )
        scores = []
        for pack_idx, (raw_pack, raw_len) in enumerate(zip(packed_idx, packed_length)):
            if not raw_pack:
                raise ValueError(f"Empty pack at index {pack_idx}.")
            length = int(raw_len)
            if length <= 0:
                raise ValueError(
                    f"packed_length[{pack_idx}] must be positive, got {length}."
                )
            scores.append(scorer.score_segment(length))
        return _PackedDatasetMeta(
            kind="indexed_no_source_lengths", pack_scores=tuple(scores)
        )

    @classmethod
    def _inspect_materialized(
        cls, dataset: Any, scorer: _CostScorer
    ) -> _PackedDatasetMeta:
        boundary_params = dataset["packing_params"]
        if len(boundary_params) != len(dataset):
            raise ValueError(
                f"packing_params length ({len(boundary_params)}) does not match "
                f"dataset length ({len(dataset)})."
            )
        scores: list[float] = []
        for row_idx, params in enumerate(boundary_params):
            if not isinstance(params, Mapping):
                raise ValueError(
                    f"packing_params[{row_idx}] must be a mapping, got {type(params).__name__}."
                )
            boundaries = params.get("sequence_boundaries")
            if not isinstance(boundaries, Sequence) or len(boundaries) < 2:
                raise ValueError(
                    f"packing_params[{row_idx}].sequence_boundaries must contain "
                    "at least two offsets."
                )
            sizes = [
                int(boundaries[i + 1]) - int(boundaries[i])
                for i in range(len(boundaries) - 1)
            ]
            if any(size <= 0 for size in sizes):
                raise ValueError(
                    f"packing_params[{row_idx}].sequence_boundaries must be "
                    f"strictly increasing, got {boundaries!r}."
                )
            right_pad = int(params.get("right_padding_length", 0) or 0)
            if right_pad < 0:
                raise ValueError(
                    f"packing_params[{row_idx}].right_padding_length must be >= 0, "
                    f"got {right_pad}."
                )
            if right_pad > 0 and sizes[-1] == right_pad:
                sizes = sizes[:-1]
            if not sizes:
                raise ValueError(
                    f"packing_params[{row_idx}] contains no non-padding segments."
                )
            scores.append(sum(scorer.score_segment(size) for size in sizes))
        return _PackedDatasetMeta(kind="materialized", pack_scores=tuple(scores))


@dataclass(frozen=True)
class _RepackProposal:
    """Candidate repacking for one step window."""

    indices: tuple[int, ...]
    updates: dict[int, list[int]]
    lengths: dict[int, int]
    scores: dict[int, float]
    expected_segments: Counter[int]


_BinItem = tuple[int, int, float]  # (segment_id, token_length, cost)


class _WindowRepacker:
    """Shallow dataset copy for per-window repacking."""

    def __init__(
        self,
        dataset: Any,
        pack_index: _PackIndex,
        capacity: int,
    ) -> None:
        self._dataset = copy.copy(dataset)
        self._original_packs = [list(pack) for pack in pack_index.packs]
        self._lengths = [int(length) for length in pack_index.lengths]
        self._capacity = int(capacity)
        self._has_packed_length = isinstance(
            getattr(dataset, "packed_length", None), (list, tuple)
        )
        if getattr(dataset, "packing_length", None) is not None:
            self._dataset.packing_length = self._capacity
        self.reset()

    @property
    def dataset(self) -> Any:
        return self._dataset

    def reset(self) -> None:
        """Restore the shallow copy's full pack index to the original packing."""
        self._dataset.packed_idx = [list(pack) for pack in self._original_packs]
        if self._has_packed_length:
            self._dataset.packed_length = [
                sum(self._lengths[seg] for seg in pack) for pack in self._original_packs
            ]

    def current_scores(
        self, indices: Sequence[int], scorer: _CostScorer
    ) -> dict[int, float]:
        """Score the currently committed packs for ``indices``."""
        packed_idx = self._dataset.packed_idx
        return {
            index: sum(
                scorer.score_segment(self._lengths[seg]) for seg in packed_idx[index]
            )
            for index in indices
        }

    def propose(
        self,
        indices: Sequence[int],
        scorer: _CostScorer,
    ) -> _RepackProposal | None:
        """Compute a candidate repacking for ``indices`` without mutating the dataset."""
        if len(set(indices)) != len(indices):
            raise ValueError("Step window repeats a pack index during repacking.")

        items: list[_BinItem] = []
        seen: set[int] = set()
        for index in indices:
            for segment in self._original_packs[index]:
                if segment in seen:
                    raise ValueError(
                        f"Segment {segment} appears more than once in step window."
                    )
                seen.add(segment)
                size = self._lengths[segment]
                items.append((segment, size, scorer.score_segment(size)))

        bins = self._pack_items(items, len(indices), self._capacity)
        if bins is None:
            total = sum(size for _, size, _ in items)
            budget = len(indices) * self._capacity
            max_seg = max((size for _, size, _ in items), default=0)
            logger.debug_rank0(
                "TorchTurbo dp rebalance repack infeasible: packs=%d segments=%d "
                "total=%d budget=%d fill=%.4f max_segment=%d",
                len(indices),
                len(items),
                total,
                budget,
                total / budget if budget else 0.0,
                max_seg,
            )
            return None

        updates: dict[int, list[int]] = {}
        lengths: dict[int, int] = {}
        scores: dict[int, float] = {}
        for index, members in zip(sorted(indices), bins):
            updates[index] = [seg for seg, _, _ in members]
            lengths[index] = sum(size for _, size, _ in members)
            scores[index] = sum(cost for _, _, cost in members)

        return _RepackProposal(
            indices=tuple(indices),
            updates=updates,
            lengths=lengths,
            scores=scores,
            expected_segments=Counter(seen),
        )

    def commit(self, proposal: _RepackProposal) -> None:
        """Atomically apply a validated proposal and assert segment conservation."""
        packed_idx = self._dataset.packed_idx
        for index, segments in proposal.updates.items():
            packed_idx[index] = segments
        if self._has_packed_length:
            packed_length = self._dataset.packed_length
            for index, length in proposal.lengths.items():
                packed_length[index] = length

        after = Counter(
            segment for index in proposal.indices for segment in packed_idx[index]
        )
        if after != proposal.expected_segments:
            raise AssertionError(
                "Re-packing violated segment conservation: "
                f"extra={dict(after - proposal.expected_segments)} "
                f"missing={dict(proposal.expected_segments - after)}"
            )

    # -- Fixed-count bin packing ---------------------------------------------

    @classmethod
    def _pack_items(
        cls,
        items: Sequence[_BinItem],
        pack_count: int,
        capacity: int,
    ) -> list[list[_BinItem]] | None:
        if pack_count <= 0 or capacity <= 0 or len(items) < pack_count:
            return None
        if any(size > capacity for _, size, _ in items):
            return None

        by_cost = sorted(items, key=lambda item: (-item[2], item[0]))

        # Cost-aware LPT into fixed pack_count bins.
        bins = cls._pack_cost_aware(by_cost, pack_count, capacity)
        if bins is not None:
            return cls._canonicalize_bins(bins)

        # First-fit decreasing, splitting heavy bins if fewer than pack_count.
        bins = cls._pack_dynamic(by_cost, pack_count, capacity, best_fit=False)
        if bins is not None:
            return cls._canonicalize_bins(bins)

        # Best-fit decreasing by size, splitting heavy bins if fewer than pack_count.
        by_size = sorted(items, key=lambda item: (-item[1], item[0]))
        bins = cls._pack_dynamic(by_size, pack_count, capacity, best_fit=True)
        if bins is not None:
            return cls._canonicalize_bins(bins)
        return None

    @staticmethod
    def _pack_cost_aware(
        items: Sequence[_BinItem], pack_count: int, capacity: int
    ) -> list[list[_BinItem]] | None:
        bin_tokens = [0] * pack_count
        bin_costs = [0.0] * pack_count
        bins: list[list[_BinItem]] = [[] for _ in range(pack_count)]
        for item in items:
            _, size, cost = item
            best = -1
            for index in range(pack_count):
                if bin_tokens[index] + size > capacity:
                    continue
                if best < 0 or (
                    bin_costs[index],
                    bin_tokens[index],
                ) < (
                    bin_costs[best],
                    bin_tokens[best],
                ):
                    best = index
            if best < 0:
                return None
            bin_tokens[best] += size
            bin_costs[best] += cost
            bins[best].append(item)
        if any(not members for members in bins):
            return None
        return bins

    @classmethod
    def _pack_dynamic(
        cls,
        items: Sequence[_BinItem],
        pack_count: int,
        capacity: int,
        *,
        best_fit: bool,
    ) -> list[list[_BinItem]] | None:
        bins: list[list[_BinItem]] = []
        bin_tokens: list[int] = []
        bin_costs: list[float] = []
        for item in items:
            _, size, cost = item
            target = -1
            for index in range(len(bins)):
                if bin_tokens[index] + size > capacity:
                    continue
                if not best_fit:
                    target = index
                    break
                if target < 0 or bin_tokens[index] > bin_tokens[target]:
                    target = index
            if target < 0:
                if len(bins) >= pack_count:
                    return None
                bins.append([item])
                bin_tokens.append(size)
                bin_costs.append(cost)
            else:
                bins[target].append(item)
                bin_tokens[target] += size
                bin_costs[target] += cost
        return cls._split_to_pack_count(bins, bin_costs, pack_count)

    @staticmethod
    def _split_to_pack_count(
        bins: list[list[_BinItem]],
        bin_costs: list[float],
        pack_count: int,
    ) -> list[list[_BinItem]] | None:
        """Split the heaviest multi-segment bins as evenly as possible to reach pack_count."""
        while len(bins) < pack_count:
            donors = [i for i, members in enumerate(bins) if len(members) >= 2]
            if not donors:
                return None
            donor = max(donors, key=lambda i: (bin_costs[i], -i))
            total_cost = bin_costs[donor]
            chosen = min(
                bins[donor],
                key=lambda item: (max(total_cost - item[2], item[2]), item[0]),
            )
            bins[donor].remove(chosen)
            bin_costs[donor] -= chosen[2]
            bins.append([chosen])
            bin_costs.append(chosen[2])
        return bins

    @staticmethod
    def _canonicalize_bins(bins: list[list[_BinItem]]) -> list[list[_BinItem]]:
        bins.sort(key=lambda members: members[0][0])
        return bins
