"""Unit tests for DPRebalancePlanner, config validation, repacking, and sampler integration."""

from __future__ import annotations

import random
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from torchturbo.engine.config import EngineConfig
from torchturbo.engine.core import DPBlockDistributedSampler, TorchTurboEngine
from torchturbo.engine.dp_rebalance import (
    DPRebalanceConfig,
    DPRebalancePlanner,
    DPRebalancePolicy,
)


# ---------------------------------------------------------------------------
# Test datasets
# ---------------------------------------------------------------------------


class RecipePacks(Dataset):
    """Minimal recipe-driven packed dataset (mirrors ms-swift PackingDataset)."""

    def __init__(self) -> None:
        self.dataset = {"lengths": [[10], [20], [30], [40], [50], [60]]}
        self.packed_idx = [[0, 1], [2], [3, 4], [5]]
        self.packing_length = 100

    def __len__(self) -> int:
        return len(self.packed_idx)

    def __getitem__(self, index: int) -> object:
        return [self.dataset["lengths"][i] for i in self.packed_idx[index]]


class FiveSixties(Dataset):
    """Recipe dataset whose segments cannot re-bin into 4 packs at capacity 100."""

    def __init__(self) -> None:
        self.dataset = {"lengths": [[60]] * 5}
        self.packed_idx = [[0], [1], [2], [3, 4]]
        self.packing_length = 100

    def __len__(self) -> int:
        return len(self.packed_idx)

    def __getitem__(self, index: int) -> object:
        return [self.dataset["lengths"][i] for i in self.packed_idx[index]]


class MaterializedRows(Dataset):
    """Minimal materialized packed rows dataset with packing_params."""

    def __init__(self) -> None:
        self.features = {"input_ids": None, "labels": None, "packing_params": None}
        self._rows = [
            (128, [0, 40, 100, 128], 28),
            (128, [0, 128], 0),
            (128, [0, 10, 20, 128], 0),
            (128, [0, 64, 128], 0),
        ]

    def __len__(self) -> int:
        return len(self._rows)

    def _row(self, index: int) -> dict[str, object]:
        row_length, boundaries, pad = self._rows[index]
        return {
            "input_ids": [0] * row_length,
            "labels": [0] * row_length,
            "packing_params": {
                "sequence_boundaries": boundaries,
                "right_padding_length": pad,
            },
        }

    def __getitem__(self, index: int | str) -> object:
        if isinstance(index, str):
            if index != "packing_params":
                raise AssertionError(
                    f"Materialized inspector must not touch column {index!r}"
                )
            return [self._row(i)["packing_params"] for i in range(len(self))]
        return self._row(index)


class UnpackedHFDataset(Dataset):
    """Ordinary unpacked variable-length HF dataset (no packing_params)."""

    def __init__(self) -> None:
        self.features = {"input_ids": None, "labels": None}
        self._rows = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [1, 2, 3, 4, 5], "labels": [1, 2, 3, 4, 5]},
        ]

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self._rows[index]


class _NoCapsDataset(Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> int:
        return index


class _WorseRepackWindow(Dataset):
    """Window where greedy re-packing widens spread/makespan even after reassignment."""

    def __init__(self) -> None:
        self.dataset = {"lengths": [[10], [3], [6], [2], [14], [3], [18]]}
        self.packed_idx = [[1, 2], [0, 4], [3], [5, 6]]
        self.packing_length = 20

    def __len__(self) -> int:
        return len(self.packed_idx)

    def __getitem__(self, index: int) -> object:
        return [self.dataset["lengths"][i] for i in self.packed_idx[index]]


class SwiftStylePacked(Dataset):
    """Dataset mimicking ms-swift PackingDataset with unique per-row tokens."""

    def __init__(self, num_rows: int = 480, capacity: int = 512, seed: int = 7) -> None:
        rng = random.Random(seed)
        self.rows: list[list[int]] = []
        lengths: list[int] = []
        for row in range(num_rows):
            length = rng.randint(1, capacity)
            lengths.append(length)
            self.rows.append([row * capacity + k for k in range(length)])
        self.dataset = {"lengths": lengths}
        self.packing_length = capacity

        order = list(range(num_rows))
        rng.shuffle(order)
        self.packed_idx: list[list[int]] = []
        self.packed_length: list[int] = []
        current: list[int] = []
        current_len = 0
        for row in order:
            length = lengths[row]
            if current and current_len + length > capacity:
                self.packed_idx.append(current)
                self.packed_length.append(current_len)
                current, current_len = [], 0
            current.append(row)
            current_len += length
            if current_len >= capacity:
                self.packed_idx.append(current)
                self.packed_length.append(current_len)
                current, current_len = [], 0
        if current:
            self.packed_idx.append(current)
            self.packed_length.append(current_len)

    def __len__(self) -> int:
        return len(self.packed_idx)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return {
            "input_ids": [
                token for row in self.packed_idx[index] for token in self.rows[row]
            ]
        }


class _WorkerVisiblePacks(Dataset):
    """Four packs, five segments; repacking redistributes them into new packs."""

    def __init__(self) -> None:
        self.dataset = {"lengths": [[64], [34], [58], [66], [36]]}
        self.packed_idx = [[0, 1], [2], [3], [4]]
        self.packing_length = 100

    def __len__(self) -> int:
        return len(self.packed_idx)

    def __getitem__(self, index: int) -> tuple[int, tuple[int, ...]]:
        return index, tuple(self.packed_idx[index])


def _cfg(**kwargs: object) -> DPRebalanceConfig:
    defaults: dict[str, object] = {"enabled": True}
    defaults.update(kwargs)
    return DPRebalanceConfig(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Configuration & EngineConfig integration
# ---------------------------------------------------------------------------


def test_config_defaults_and_validation() -> None:
    default = DPRebalanceConfig()
    assert default.enabled is False
    assert default.cost_model == "quadratic"
    assert (default.alpha, default.beta, default.gamma) == (1.0, 0.0, 0.0)
    assert default.capacity_margin == 1024

    # None weights fall back to defaults (YAML null compatibility).
    from_nulls = DPRebalanceConfig.from_value(
        {"enabled": "true", "cost_model": "hybrid", "alpha": None, "beta": 2.0, "gamma": None}
    )
    assert from_nulls.enabled is True
    assert (from_nulls.alpha, from_nulls.beta, from_nulls.gamma) == (1.0, 2.0, 0.0)

    for bad_model in (None, "none", "", "ffd_squares", "unknown"):
        with pytest.raises(ValueError):
            DPRebalanceConfig(enabled=True, cost_model=bad_model)  # type: ignore[arg-type]

    for bad_margin in (-1, True, None):
        with pytest.raises(ValueError):
            DPRebalanceConfig(enabled=True, capacity_margin=bad_margin)  # type: ignore[arg-type]

    for bad_weight in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            DPRebalanceConfig(enabled=True, cost_model="hybrid", alpha=bad_weight)  # type: ignore[arg-type]

    # All-zero hybrid weights are rejected.
    with pytest.raises(ValueError):
        DPRebalanceConfig(
            enabled=True, cost_model="hybrid", alpha=0.0, beta=0.0, gamma=0.0
        )


def test_engine_config_parses_dp_rebalance() -> None:
    cfg = EngineConfig.from_dict(
        {
            "dp_rebalance": {
                "enabled": "true",
                "cost_model": "hybrid",
                "alpha": 2.0,
                "beta": 0.5,
                "gamma": 1.0,
                "capacity_margin": 512,
            }
        }
    )
    assert isinstance(cfg.dp_rebalance, DPRebalanceConfig)
    assert cfg.dp_rebalance.enabled is True
    assert cfg.dp_rebalance.cost_model == "hybrid"
    assert (cfg.dp_rebalance.alpha, cfg.dp_rebalance.beta, cfg.dp_rebalance.gamma) == (
        2.0,
        0.5,
        1.0,
    )
    assert cfg.dp_rebalance.capacity_margin == 512

    with pytest.raises(TypeError):
        EngineConfig(dp_rebalance="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Input validation & Policy resolution
# ---------------------------------------------------------------------------


def test_planner_rejects_disabled_config_and_invalid_dimensions() -> None:
    dataset = RecipePacks()
    with pytest.raises(ValueError, match="enabled"):
        DPRebalancePlanner(
            DPRebalanceConfig(enabled=False),
            dataset,
            dp_size=2,
            batch_size=1,
            rank_block=2,
        )

    for dp_size in (0, -2):
        with pytest.raises(ValueError):
            DPRebalancePlanner(
                _cfg(), dataset, dp_size=dp_size, batch_size=1, rank_block=2
            )

    with pytest.raises(ValueError):
        DPRebalancePlanner(_cfg(), dataset, dp_size=2, batch_size=0, rank_block=2)
    with pytest.raises(ValueError):
        DPRebalancePlanner(_cfg(), dataset, dp_size=2, batch_size=1, rank_block=0)
    with pytest.raises(ValueError, match="divisible"):
        DPRebalancePlanner(_cfg(), dataset, dp_size=2, batch_size=3, rank_block=4)


def test_planner_dp_size_one_resolves_to_none_policy_without_scanning() -> None:
    # Even an unrecognized dataset is accepted when dp_size == 1 (no-op passthrough).
    dataset = _NoCapsDataset()
    planner = DPRebalancePlanner(
        _cfg(), dataset, dp_size=1, batch_size=1, rank_block=2
    )
    assert planner.policy is DPRebalancePolicy.NONE
    assert planner.dataset is dataset
    assert planner.plan_epoch([[0, 1, 2, 3]]) == [[0, 1, 2, 3]]


def test_planner_fails_fast_on_unrecognized_or_unpacked_datasets() -> None:
    for dataset in (_NoCapsDataset(), UnpackedHFDataset()):
        with pytest.raises(ValueError, match="not a recognized packed dataset"):
            DPRebalancePlanner(_cfg(), dataset, dp_size=2, batch_size=1, rank_block=1)


def test_planner_fails_fast_on_corrupted_recipe_datasets() -> None:
    # Duplicate source-row reference
    dup = RecipePacks()
    dup.packed_idx = [[0], [1, 0], [2], [3]]
    with pytest.raises(ValueError, match="Duplicate source row"):
        DPRebalancePlanner(_cfg(), dup, dp_size=2, batch_size=1, rank_block=2)

    # Out-of-range source-row reference
    oob = RecipePacks()
    oob.packed_idx = [[0], [99], [2], [3]]
    with pytest.raises(ValueError, match="out of range"):
        DPRebalancePlanner(_cfg(), oob, dp_size=2, batch_size=1, rank_block=2)

    # Empty pack
    empty_pack = RecipePacks()
    empty_pack.packed_idx = [[0], [], [2], [3]]
    with pytest.raises(ValueError, match="Empty pack"):
        DPRebalancePlanner(_cfg(), empty_pack, dp_size=2, batch_size=1, rank_block=2)

    # Non-positive segment length
    zero_len = RecipePacks()
    zero_len.dataset = {"lengths": [[0], [20], [30], [40], [50], [60]]}
    with pytest.raises(ValueError, match="positive length"):
        DPRebalancePlanner(_cfg(), zero_len, dp_size=2, batch_size=1, rank_block=2)

    # Non-positive capacity
    zero_cap = RecipePacks()
    zero_cap.packing_length = 0
    with pytest.raises(ValueError, match="positive packing_length"):
        DPRebalancePlanner(_cfg(), zero_cap, dp_size=2, batch_size=1, rank_block=2)


def test_planner_fails_fast_on_corrupted_materialized_packing_params() -> None:
    bad = MaterializedRows()
    bad._rows = [(128, [0, 60, 40], 0), (128, [0, 128], 0)]
    with pytest.raises(ValueError, match="strictly increasing"):
        DPRebalancePlanner(_cfg(), bad, dp_size=2, batch_size=1, rank_block=1)

    empty_seg = MaterializedRows()
    empty_seg._rows = [(128, [0, 128], 128), (128, [0, 128], 0)]
    with pytest.raises(ValueError, match="no non-padding segments"):
        DPRebalancePlanner(_cfg(), empty_seg, dp_size=2, batch_size=1, rank_block=1)


def test_policy_resolution_matrix() -> None:
    # 1. Recipe dataset with drop_last=True, allow_repack=True -> REPACK
    recipe = RecipePacks()
    planner = DPRebalancePlanner(
        _cfg(), recipe, dp_size=2, batch_size=1, rank_block=2
    )
    assert planner.policy is DPRebalancePolicy.REPACK
    assert planner.dataset is not recipe

    # 2. Unreferenced filtered source rows still allow REPACK.
    filtered = RecipePacks()
    filtered.dataset = {"lengths": [[10], [20], [30], [40], [50], [60], [999]]}
    planner_filtered = DPRebalancePlanner(
        _cfg(), filtered, dp_size=2, batch_size=1, rank_block=2
    )
    assert planner_filtered.policy is DPRebalancePolicy.REPACK

    # 3. Tuple packed_length is converted to a mutable list on shallow copy -> REPACK
    tuple_len = RecipePacks()
    tuple_len.packed_length = (30, 30, 90, 60)
    planner_tuple = DPRebalancePlanner(
        _cfg(), tuple_len, dp_size=2, batch_size=1, rank_block=2
    )
    assert planner_tuple.policy is DPRebalancePolicy.REPACK
    assert isinstance(planner_tuple.dataset.packed_length, list)
    assert isinstance(tuple_len.packed_length, tuple)

    # 4. drop_last=False or allow_repack=False -> REASSIGN
    for kwargs in ({"drop_last": False}, {"allow_repack": False}):
        p = DPRebalancePlanner(
            _cfg(), recipe, dp_size=2, batch_size=1, rank_block=2, **kwargs
        )
        assert p.policy is DPRebalancePolicy.REASSIGN
        assert p.dataset is recipe

    # 5. Materialized packed dataset -> REASSIGN (never touches input_ids)
    mat = MaterializedRows()
    p_mat = DPRebalancePlanner(_cfg(), mat, dp_size=2, batch_size=1, rank_block=2)
    assert p_mat.policy is DPRebalancePolicy.REASSIGN
    assert p_mat.dataset is mat

    # 6. ConcatDataset / Subset wrappers -> REASSIGN
    concat = ConcatDataset([RecipePacks(), RecipePacks()])
    p_concat = DPRebalancePlanner(_cfg(), concat, dp_size=2, batch_size=1, rank_block=2)
    assert p_concat.policy is DPRebalancePolicy.REASSIGN
    assert p_concat.dataset is concat

    subset = Subset(RecipePacks(), [0, 1, 2, 3])
    p_sub = DPRebalancePlanner(_cfg(), subset, dp_size=2, batch_size=1, rank_block=2)
    assert p_sub.policy is DPRebalancePolicy.REASSIGN
    assert p_sub.dataset is subset

    # 7. Recipe dataset without source lengths (only packed_length) -> REASSIGN
    no_src = RecipePacks()
    del no_src.dataset
    no_src.packed_length = [30, 30, 90, 60]
    p_no_src = DPRebalancePlanner(_cfg(), no_src, dp_size=2, batch_size=1, rank_block=2)
    assert p_no_src.policy is DPRebalancePolicy.REASSIGN
    assert p_no_src.dataset is no_src


# ---------------------------------------------------------------------------
# Repacking, proposal/commit isolation, and capacity_margin
# ---------------------------------------------------------------------------


def test_repack_preserves_segments_capacity_and_base_dataset() -> None:
    base = RecipePacks()
    planner = DPRebalancePlanner(
        _cfg(cost_model="quadratic", capacity_margin=0),
        base,
        dp_size=2,
        batch_size=1,
        rank_block=2,
    )
    assert planner.policy is DPRebalancePolicy.REPACK

    planned = planner.plan_epoch([[0, 1], [2, 3]])
    assert sorted(x for row in planned for x in row) == [0, 1, 2, 3]
    # Segment multiset preserved and capacity respected.
    recipe = planner.dataset.packed_idx
    assert sorted(seg for pack in recipe for seg in pack) == [0, 1, 2, 3, 4, 5]
    sizes = [10, 20, 30, 40, 50, 60]
    assert all(sum(sizes[seg] for seg in pack) <= 100 for pack in recipe)
    # Original dataset untouched.
    assert base.packed_idx == [[0, 1], [2], [3, 4], [5]]
    # Deterministic across repeated plan_epoch calls.
    snapshot = [list(pack) for pack in recipe]
    assert planner.plan_epoch([[0, 1], [2, 3]]) == planned
    assert planner.dataset.packed_idx == snapshot


def test_capacity_margin_enables_tight_window_repack() -> None:
    # Five 60-token segments cannot fit 4 packs at capacity 100, but do at 120.
    tight = FiveSixties()
    p_fail = DPRebalancePlanner(
        _cfg(capacity_margin=0), tight, dp_size=4, batch_size=1, rank_block=1
    )
    planned_fail = p_fail.plan_epoch([[0], [1], [2], [3]])
    assert sorted(x for row in planned_fail for x in row) == [0, 1, 2, 3]
    assert p_fail.dataset.packed_idx == [[0], [1], [2], [3, 4]]

    p_margin = DPRebalancePlanner(
        _cfg(capacity_margin=20), FiveSixties(), dp_size=4, batch_size=1, rank_block=1
    )
    planned_ok = p_margin.plan_epoch([[0], [1], [2], [3]])
    assert sorted(x for row in planned_ok for x in row) == [0, 1, 2, 3]
    assert p_margin.dataset.packing_length == 120
    assert sorted(seg for pack in p_margin.dataset.packed_idx for seg in pack) == [0, 1, 2, 3, 4]
    assert all(len(pack) * 60 <= 120 for pack in p_margin.dataset.packed_idx)


def test_worse_repack_is_not_committed() -> None:
    base = _WorseRepackWindow()
    planner = DPRebalancePlanner(
        _cfg(cost_model="quadratic", capacity_margin=0),
        base,
        dp_size=2,
        batch_size=1,
        rank_block=2,
    )
    planned = planner.plan_epoch([[0, 1], [2, 3]])
    assert planner.dataset.packed_idx == [[1, 2], [0, 4], [3], [5, 6]]
    assert sorted(x for row in planned for x in row) == [0, 1, 2, 3]


def test_ffd_fallback_splits_even_cost_bins_instead_of_failing_on_empty_bins() -> None:
    # Verify _pack_dynamic splits the heaviest multi-segment bin evenly when FFD
    # packs into fewer than pack_count bins, and _pack_items falls back from Tier 1
    # (cost-aware LPT) to Tier 2/3 when Tier 1 dead-ends on capacity fragmentation.
    from torchturbo.engine.dp_rebalance import _WindowRepacker

    small_items = [
        (0, 50, 2500.0),
        (1, 40, 1600.0),
        (2, 30, 900.0),
        (3, 20, 400.0),
        (4, 10, 100.0),
    ]
    bins = _WindowRepacker._pack_dynamic(
        small_items, pack_count=4, capacity=100, best_fit=False
    )
    assert bins is not None
    assert len(bins) == 4
    assert all(len(members) >= 1 for members in bins)
    assert sorted(seg for members in bins for seg, _, _ in members) == [0, 1, 2, 3, 4]
    # Heaviest bin [50, 40, 10] gets split evenly (40 split out rather than 10).
    max_bin_cost = max(sum(cost for _, _, cost in members) for members in bins)
    assert max_bin_cost <= 2600.0

    # Adversarial for Tier 1: cap=100, 3 packs, [65, 65, 35, 35, 34, 34, 32] (sum=300).
    # Tier 1 puts 65->b0, 65->b1, 35->b2, 35->b2(70), 34->b0(99), 34->b1(99) -> 32 dead-ends.
    # FFD/BFD packs [65, 35], [65, 35], [34, 34, 32] -> exact fit.
    adv = [
        (0, 65, 65.0**2),
        (1, 65, 65.0**2),
        (2, 35, 35.0**2),
        (3, 35, 35.0**2),
        (4, 34, 34.0**2),
        (5, 34, 34.0**2),
        (6, 32, 32.0**2),
    ]
    assert _WindowRepacker._pack_cost_aware(adv, 3, 100) is None
    solved = _WindowRepacker._pack_items(adv, 3, 100)
    assert solved is not None
    assert len(solved) == 3
    assert all(sum(sz for _, sz, _ in b) <= 100 for b in solved)
    assert sorted(seg for b in solved for seg, _, _ in b) == list(range(7))


# ---------------------------------------------------------------------------
# Cross-DP reassignment: cost models, spread/makespan, SGD equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cost_model", "kwargs"),
    [
        ("linear", {}),
        ("quadratic", {}),
        ("hybrid", {"alpha": 1.0, "beta": 2.0, "gamma": 5.0}),
    ],
)
def test_planner_balances_skewed_step_across_cost_models(
    cost_model: str, kwargs: dict[str, float]
) -> None:
    # 16 single-segment packs of lengths 1..16; rank 3 holds the 4 heaviest.
    ds = RecipePacks()
    ds.dataset = {"lengths": [[n] for n in range(1, 17)]}
    ds.packed_idx = [[i] for i in range(16)]
    ds.packing_length = 1024

    planner = DPRebalancePlanner(
        _cfg(cost_model=cost_model, **kwargs),
        ds,
        dp_size=4,
        batch_size=1,
        rank_block=4,
        allow_repack=False,
    )
    assert planner.policy is DPRebalancePolicy.REASSIGN
    original = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
    planned = planner.plan_epoch(original)

    assert sorted(x for row in planned for x in row) == list(range(16))
    assert all(len(row) == 4 for row in planned)

    score = planner._scorer.score_segment
    orig_loads = [sum(score(i + 1) for i in row) for row in original]
    new_loads = [sum(score(i + 1) for i in row) for row in planned]
    assert max(new_loads) < max(orig_loads)

    def spread(blocks: list[list[int]]) -> float:
        return max(
            max(score(row[k] + 1) for row in blocks)
            - min(score(row[k] + 1) for row in blocks)
            for k in range(4)
        )

    assert spread(planned) < spread(original)


def test_balancer_never_worsens_microstep_wait_or_makespan() -> None:
    rng = random.Random(71)
    for _ in range(40):
        lengths = [rng.randint(1, 131072) for _ in range(32)]
        ds = RecipePacks()
        ds.dataset = {"lengths": [[n] for n in lengths]}
        ds.packed_idx = [[i] for i in range(32)]
        ds.packing_length = 131072

        planner = DPRebalancePlanner(
            _cfg(cost_model="quadratic"),
            ds,
            dp_size=8,
            batch_size=1,
            rank_block=4,
            allow_repack=False,
        )
        original = [list(range(rank * 4, (rank + 1) * 4)) for rank in range(8)]
        planned = planner.plan_epoch(original)

        orig_wait = sum(max(lengths[row[k]] ** 2 for row in original) for k in range(4))
        new_wait = sum(max(lengths[row[k]] ** 2 for row in planned) for k in range(4))
        orig_makespan = max(sum(lengths[i] ** 2 for i in row) for row in original)
        new_makespan = max(sum(lengths[i] ** 2 for i in row) for row in planned)
        assert new_wait <= orig_wait + 1e-8
        assert new_makespan <= orig_makespan + 1e-8


def test_optimizer_update_equivalence() -> None:
    torch.manual_seed(42)
    x = torch.randn(32, 5, dtype=torch.float64)
    target = torch.randn(32, 3, dtype=torch.float64)
    first = torch.nn.Linear(5, 3, dtype=torch.float64)
    second = torch.nn.Linear(5, 3, dtype=torch.float64)
    second.load_state_dict(first.state_dict())

    ds = RecipePacks()
    ds.dataset = {"lengths": [[i + 1] for i in range(32)]}
    ds.packed_idx = [[i] for i in range(32)]
    ds.packing_length = 64
    planner = DPRebalancePlanner(
        _cfg(cost_model="quadratic"),
        ds,
        dp_size=8,
        batch_size=1,
        rank_block=4,
        allow_repack=False,
    )
    original = [list(range(rank * 4, (rank + 1) * 4)) for rank in range(8)]
    balanced = planner.plan_epoch(original)

    for model, groups in [(first, original), (second, balanced)]:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        for row in groups:
            for index in row:
                ((model(x[index]) - target[index]).square().sum() / 32).backward()
        optimizer.step()
    for a, z in zip(first.parameters(), second.parameters()):
        torch.testing.assert_close(a, z, rtol=1e-12, atol=1e-12)


def test_plan_epoch_fails_fast_on_bad_stream_shapes() -> None:
    planner = DPRebalancePlanner(
        _cfg(), RecipePacks(), dp_size=2, batch_size=1, rank_block=2
    )
    with pytest.raises(ValueError, match="Expected 2 DP streams"):
        planner.plan_epoch([[0, 1]])
    with pytest.raises(ValueError, match="same length"):
        planner.plan_epoch([[0, 1], [2]])
    with pytest.raises(ValueError, match="divisible"):
        planner.plan_epoch([[0, 1, 2], [3, 0, 1]])


# ---------------------------------------------------------------------------
# Sampler, multi-epoch reset, SP consistency, and worker visibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 42])
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_sampler_batch_membership_and_sp_agreement(
    seed: int, shuffle: bool, batch_size: int
) -> None:
    rng = random.Random(19)
    ds = RecipePacks()
    ds.dataset = {"lengths": [[rng.randint(1, 131072)] for _ in range(193)]}
    ds.packed_idx = [[i] for i in range(193)]
    ds.packing_length = 131072

    block = 4 * batch_size
    before = []
    after = []
    for dp_rank in range(4):
        options = dict(
            dataset=ds,
            num_replicas=8,
            rank=dp_rank * 2,
            dp_size=4,
            dp_rank=dp_rank,
            rank_block=block,
            shuffle=shuffle,
            seed=seed,
            drop_last=True,
        )
        base = DPBlockDistributedSampler(**options)
        base.set_epoch(1)
        planner = DPRebalancePlanner(
            _cfg(cost_model="quadratic"),
            ds,
            dp_size=4,
            batch_size=batch_size,
            rank_block=block,
            allow_repack=False,
        )
        candidate = DPBlockDistributedSampler(**options, rebalance_planner=planner)
        candidate.set_epoch(1)
        before.append(list(base))
        after.append(list(candidate))
        assert len(candidate) == len(base)

        replica = DPBlockDistributedSampler(
            **{**options, "rank": dp_rank * 2 + 1}, rebalance_planner=planner
        )
        replica.set_epoch(1)
        assert list(replica) == after[-1]

    for start in range(0, len(before[0]), block):
        original = Counter(
            tuple(row[i : i + batch_size])
            for row in before
            for i in range(start, start + block, batch_size)
        )
        balanced = Counter(
            tuple(row[i : i + batch_size])
            for row in after
            for i in range(start, start + block, batch_size)
        )
        assert original == balanced


@pytest.mark.parametrize("epoch", [0, 1, 3])
def test_swift_recipe_step_token_conservation_under_repack(epoch: int) -> None:
    dataset = SwiftStylePacked()
    dp_size, sp_size, ga, batch_size = 4, 2, 2, 1
    rank_block = ga * batch_size

    def build_streams(use_planner: bool):
        streams = []
        resolved_ds = dataset
        for dp_rank in range(dp_size):
            planner = (
                DPRebalancePlanner(
                    _cfg(cost_model="quadratic"),
                    dataset,
                    dp_size=dp_size,
                    batch_size=batch_size,
                    rank_block=rank_block,
                )
                if use_planner
                else None
            )
            ds_for_rank = planner.dataset if planner is not None else dataset
            if planner is not None:
                assert planner.policy is DPRebalancePolicy.REPACK
                resolved_ds = ds_for_rank
            sampler = DPBlockDistributedSampler(
                dataset=ds_for_rank,
                num_replicas=dp_size * sp_size,
                rank=dp_rank * sp_size,
                dp_size=dp_size,
                dp_rank=dp_rank,
                rank_block=rank_block,
                shuffle=True,
                seed=42,
                drop_last=True,
                rebalance_planner=planner,
            )
            sampler.set_epoch(epoch)
            streams.append(list(sampler))
        return streams, resolved_ds

    baseline, _ = build_streams(False)
    planned, resolved = build_streams(True)

    base_tokens_epoch: Counter[int] = Counter()
    planned_tokens_epoch: Counter[int] = Counter()
    for start in range(0, len(baseline[0]), rank_block):
        base_step = [row[start : start + rank_block] for row in baseline]
        planned_step = [row[start : start + rank_block] for row in planned]
        assert Counter(i for row in base_step for i in row) == Counter(
            i for row in planned_step for i in row
        )
        base_tokens = Counter(
            t for row in base_step for i in row for t in dataset[i]["input_ids"]
        )
        planned_tokens = Counter(
            t for row in planned_step for i in row for t in resolved[i]["input_ids"]
        )
        assert planned_tokens == base_tokens
        base_tokens_epoch.update(base_tokens)
        planned_tokens_epoch.update(planned_tokens)
        assert all(
            len(resolved[i]["input_ids"]) <= resolved.packing_length
            for row in planned_step
            for i in row
        )

    assert planned_tokens_epoch == base_tokens_epoch
    assert resolved.packed_idx != dataset.packed_idx


def test_plan_epoch_resets_recipes_across_epochs_when_later_window_falls_back() -> None:
    # Epoch 0 repacks window [0, 1, 2, 3]; Epoch 1 moves pack 0 into a window
    # that cannot fit capacity 100 (five segments >= 50 in 4 packs). Resetting
    # at plan_epoch start guarantees pack 0 reverts cleanly to its original recipe.
    ds = RecipePacks()
    ds.dataset = {
        "lengths": [[40], [40], [10], [10], [50], [50], [60], [60], [60], [60], [60]]
    }
    ds.packed_idx = [
        [0, 4], [1, 5], [2], [3],
        [6], [7], [8], [9, 10],
    ]
    ds.packing_length = 100

    planner = DPRebalancePlanner(
        _cfg(cost_model="quadratic", capacity_margin=0),
        ds,
        dp_size=2,
        batch_size=1,
        rank_block=2,
    )
    # Epoch 0: window 0 [0,1,2,3] repacks; window 1 [4,5,6,7] falls back.
    planner.plan_epoch([[0, 1, 4, 5], [2, 3, 6, 7]])
    assert planner.dataset.packed_idx[:4] != ds.packed_idx[:4]
    assert planner.dataset.packed_idx[4:] == ds.packed_idx[4:]

    # Epoch 1: window 0 [0,4,6,7] has segments [40,50,60,60,60,60] -> cannot fit
    # 4 packs of capacity 100, so pack 0 must revert to original [0, 4].
    planner.plan_epoch([[0, 4, 1, 2], [6, 7, 3, 5]])
    assert planner.dataset.packed_idx[0] == [0, 4]
    assert sorted(seg for pack in planner.dataset.packed_idx for seg in pack) == list(
        range(11)
    )


def _first_item(batch: list[tuple[int, tuple[int, ...]]]) -> tuple[int, tuple[int, ...]]:
    return batch[0]


def _read_with_workers(
    dataset: Dataset, *, dp_rank: int, planner: DPRebalancePlanner, num_workers: int
) -> dict[int, tuple[int, ...]]:
    sampler = DPBlockDistributedSampler(
        dataset,
        num_replicas=2,
        rank=dp_rank,
        dp_size=2,
        dp_rank=dp_rank,
        rank_block=2,
        shuffle=False,
        seed=0,
        drop_last=True,
        rebalance_planner=planner,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=True,
        collate_fn=_first_item,
    )
    return {index: recipe for index, recipe in loader}


@pytest.mark.parametrize("num_workers", [0, 2])
def test_dataloader_workers_see_repacked_recipes(num_workers: int) -> None:
    seen: dict[int, tuple[int, ...]] = {}
    expected: dict[int, tuple[int, ...]] | None = None
    for dp_rank in range(2):
        base_dataset = _WorkerVisiblePacks()
        planner = DPRebalancePlanner(
            _cfg(cost_model="quadratic"),
            base_dataset,
            dp_size=2,
            batch_size=1,
            rank_block=2,
        )
        assert planner.policy is DPRebalancePolicy.REPACK
        seen.update(
            _read_with_workers(
                planner.dataset,
                dp_rank=dp_rank,
                planner=planner,
                num_workers=num_workers,
            )
        )
        if expected is None:
            expected = {
                index: tuple(planner.dataset.packed_idx[index])
                for index in range(len(base_dataset))
            }
    assert seen == expected


# ---------------------------------------------------------------------------
# TorchTurboEngine.create_dataloader wiring
# ---------------------------------------------------------------------------


def test_create_dataloader_skips_planner_when_disabled_and_wires_when_enabled() -> None:
    def make_fake_engine(enabled: bool):
        engine = object.__new__(TorchTurboEngine)
        engine.config = EngineConfig(
            dp_rebalance=DPRebalanceConfig(enabled=enabled), gbs=4
        )
        engine.backend = SimpleNamespace(
            get_dp_info=lambda: {"dp_size": 2, "dp_rank": 0},
            get_sp_info=lambda: {"sp_size": 1, "sp_rank": 0},
        )
        return engine

    ds = RecipePacks()
    with patch("torch.distributed.get_world_size", return_value=2), patch(
        "torch.distributed.get_rank", return_value=0
    ):
        # Disabled: no planner created, original dataset passed directly.
        dl_off = make_fake_engine(False).create_dataloader(ds, batch_size=1, pin_memory=False)
        assert dl_off.sampler.rebalance_planner is None
        assert dl_off.dataset is ds

        # Enabled: planner created, shallow copy dataset passed to loader & sampler.
        dl_on = make_fake_engine(True).create_dataloader(ds, batch_size=1, pin_memory=False)
        planner = dl_on.sampler.rebalance_planner
        assert isinstance(planner, DPRebalancePlanner)
        assert planner.policy is DPRebalancePolicy.REPACK
        assert dl_on.dataset is planner.dataset
        assert dl_on.dataset is not ds
        assert dl_on.sampler.dataset is planner.dataset

        # Enabled with persistent_workers + num_workers > 0 -> REASSIGN on original dataset.
        dl_pw = make_fake_engine(True).create_dataloader(
            ds, batch_size=1, num_workers=2, persistent_workers=True, pin_memory=False
        )
        assert dl_pw.sampler.rebalance_planner.policy is DPRebalancePolicy.REASSIGN
        assert dl_pw.dataset is ds
