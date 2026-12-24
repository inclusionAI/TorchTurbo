"""Unit tests for DPRebalancePlanner, FLOPs scoring, tiered repacking, and sampler integration."""

from __future__ import annotations

import random
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from transformers.configuration_utils import PretrainedConfig

from torchturbo.engine.config import EngineConfig
from torchturbo.engine.core import DPBlockDistributedSampler, TorchTurboEngine
from torchturbo.engine.dp_rebalance import (
    DPRebalanceConfig,
    DPRebalancePlanner,
    DPRebalancePolicy,
    _FlopsScorer,
    _WindowRepacker,
)
from torchturbo.engine.metrics.flops import BaseModelFlops, Component, DenseLLMFlops
from torchturbo.models.bailing_moe_v3_vl.mfu import BailingMoeV3VLFlops
from torchturbo.models.qwen3_5_moe.mfu import Qwen3_5MoeFlops


# ---------------------------------------------------------------------------
# Model configs & FLOPs recipes for testing
# ---------------------------------------------------------------------------


def _dense_config() -> PretrainedConfig:
    return PretrainedConfig(
        num_hidden_layers=32,
        hidden_size=4096,
        intermediate_size=11008,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=152064,
    )


def _bailing_vl_config() -> PretrainedConfig:
    return PretrainedConfig(
        model_type="bailing_moe_v3_vl",
        text_config=PretrainedConfig(
            num_hidden_layers=42,
            hidden_size=2560,
            intermediate_size=6144,
            first_k_dense_replace=2,
            moe_intermediate_size=768,
            num_experts_per_tok=8,
            num_attention_heads=32,
            q_lora_rank=None,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            num_experts=512,
            num_key_value_heads=32,
            head_dim=128,
            vocab_size=157184,
            moe_shared_expert_intermediate_size=768,
            layer_group_size=6,
            short_conv_kernel_size=4,
            gated_attention_proj_granularity_type="head_wise",
            no_kda_lora=True,
            num_nextn_predict_layers=1,
        ),
        vision_config=PretrainedConfig(
            depth=27,
            hidden_size=1152,
            intermediate_size=4304,
            num_heads=16,
            in_channels=3,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=4096,
            disable_merger_proj=True,
        ),
    )


def _qwen35_moe_config() -> PretrainedConfig:
    return PretrainedConfig(
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 12,
        hidden_size=4096,
        intermediate_size=12288,
        moe_intermediate_size=1536,
        num_experts=128,
        num_experts_per_tok=8,
        shared_expert_intermediate_size=1536,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        vocab_size=152064,
        mtp_num_hidden_layers=1,
    )


class _PureQuadraticFlops(BaseModelFlops):
    """Minimal pure-quadratic recipe for deterministic edge-case unit tests."""

    def components(self) -> list[Component]:
        return [Component("attn", sum(s * s for s in self.profile.seq_segments or [self.profile.seq_length]))]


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


class _FakeLazyWrapper:
    """Mimics ms-swift LazyLLMDataset wrapping an HF dataset without column_names."""

    def __init__(self, inner: object) -> None:
        self.dataset = inner

    def __len__(self) -> int:
        return len(self.dataset)  # type: ignore[arg-type]


class _FakeHFDataset:
    def __init__(self, lengths: list[list[int]]) -> None:
        self.column_names = ["messages", "lengths"]
        self._lengths = lengths

    def __len__(self) -> int:
        return len(self._lengths)

    def __getitem__(self, key: str) -> list[list[int]]:
        if key != "lengths":
            raise KeyError(key)
        return self._lengths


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


def _make_planner(
    dataset: object,
    *,
    config: DPRebalanceConfig | None = None,
    flops_cls: type[BaseModelFlops] = DenseLLMFlops,
    model_config: PretrainedConfig | None = None,
    dp_size: int = 2,
    batch_size: int = 1,
    rank_block: int = 2,
    drop_last: bool = True,
    allow_repack: bool = True,
) -> DPRebalancePlanner:
    return DPRebalancePlanner(
        config or _cfg(),
        dataset,
        flops_cls=flops_cls,
        model_config=model_config or _dense_config(),
        dp_size=dp_size,
        batch_size=batch_size,
        rank_block=rank_block,
        drop_last=drop_last,
        allow_repack=allow_repack,
    )


# ---------------------------------------------------------------------------
# Configuration & EngineConfig integration
# ---------------------------------------------------------------------------


def test_config_defaults_and_validation() -> None:
    default = DPRebalanceConfig()
    assert default.enabled is False

    parsed = DPRebalanceConfig.from_value({"enabled": "true"})
    assert parsed.enabled is True

    # Unknown configuration keys are rejected.
    for unknown_key in ("cost_model", "capacity_margin", "window_steps"):
        with pytest.raises(TypeError):
            DPRebalanceConfig.from_value({"enabled": True, unknown_key: 1})


def test_engine_config_parses_dp_rebalance() -> None:
    cfg = EngineConfig.from_dict({"dp_rebalance": {"enabled": "true"}})
    assert isinstance(cfg.dp_rebalance, DPRebalanceConfig)
    assert cfg.dp_rebalance.enabled is True

    with pytest.raises(TypeError):
        EngineConfig(dp_rebalance="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Automatic BaseModelFlops scoring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("flops_cls", "model_cfg"),
    [
        (DenseLLMFlops, _dense_config()),
        (BailingMoeV3VLFlops, _bailing_vl_config()),
        (Qwen3_5MoeFlops, _qwen35_moe_config()),
    ],
)
def test_flops_scorer_matches_model_recipe_and_caches(
    flops_cls: type[BaseModelFlops], model_cfg: PretrainedConfig
) -> None:
    scorer = _FlopsScorer(flops_cls, model_cfg)
    assert scorer.name == flops_cls.__name__
    s_short = scorer.score_segment(512)
    s_long = scorer.score_segment(16384)
    # Strictly superlinear in segment length because attention adds O(s^2).
    assert s_long > s_short * (16384 / 512)
    # Cached lookup returns identical value without re-instantiating recipe.
    assert scorer.score_segment(512) == s_short
    assert 512 in scorer._cache and 16384 in scorer._cache


def test_flops_scorer_rejects_invalid_recipe_or_config() -> None:
    with pytest.raises(TypeError, match="BaseModelFlops"):
        _FlopsScorer(object, _dense_config())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PretrainedConfig"):
        _FlopsScorer(DenseLLMFlops, {"hidden_size": 64})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Input validation & Policy resolution
# ---------------------------------------------------------------------------


def test_planner_rejects_disabled_config_and_invalid_dimensions() -> None:
    dataset = RecipePacks()
    with pytest.raises(ValueError, match="enabled"):
        _make_planner(dataset, config=DPRebalanceConfig(enabled=False))

    for dp_size in (0, -2):
        with pytest.raises(ValueError):
            _make_planner(dataset, dp_size=dp_size)

    with pytest.raises(ValueError):
        _make_planner(dataset, batch_size=0)
    with pytest.raises(ValueError):
        _make_planner(dataset, rank_block=0)
    with pytest.raises(ValueError, match="divisible"):
        _make_planner(dataset, batch_size=3, rank_block=4)


def test_planner_dp_size_one_resolves_to_none_policy_without_scanning() -> None:
    dataset = _NoCapsDataset()
    planner = _make_planner(dataset, dp_size=1)
    assert planner.policy is DPRebalancePolicy.NONE
    assert planner.dataset is dataset
    assert planner.plan_epoch([[0, 1, 2, 3]]) == [[0, 1, 2, 3]]


def test_planner_fails_fast_on_unrecognized_or_unpacked_datasets() -> None:
    for dataset in (_NoCapsDataset(), UnpackedHFDataset()):
        with pytest.raises(ValueError, match="not a recognized packed dataset"):
            _make_planner(dataset, dp_size=2, batch_size=1, rank_block=1)


def test_planner_fails_fast_on_corrupted_or_sourceless_recipe_datasets() -> None:
    # Indexed packed dataset without resolvable source lengths raises ValueError.
    no_src = RecipePacks()
    del no_src.dataset
    no_src.packed_length = [30, 30, 90, 60]
    with pytest.raises(ValueError, match="missing per-sample source lengths"):
        _make_planner(no_src)

    # Duplicate source-row reference
    dup = RecipePacks()
    dup.packed_idx = [[0], [1, 0], [2], [3]]
    with pytest.raises(ValueError, match="Duplicate source row"):
        _make_planner(dup)

    # Out-of-range source-row reference
    oob = RecipePacks()
    oob.packed_idx = [[0], [99], [2], [3]]
    with pytest.raises(ValueError, match="out of range"):
        _make_planner(oob)

    # Empty pack
    empty_pack = RecipePacks()
    empty_pack.packed_idx = [[0], [], [2], [3]]
    with pytest.raises(ValueError, match="Empty pack"):
        _make_planner(empty_pack)

    # Non-positive segment length
    zero_len = RecipePacks()
    zero_len.dataset = {"lengths": [[0], [20], [30], [40], [50], [60]]}
    with pytest.raises(ValueError, match="positive length"):
        _make_planner(zero_len)

    # Non-positive capacity
    zero_cap = RecipePacks()
    zero_cap.packing_length = 0
    with pytest.raises(ValueError, match="positive packing_length"):
        _make_planner(zero_cap)


def test_inspector_unwraps_nested_lazy_dataset_wrappers() -> None:
    # Mirrors ms-swift: PackingDataset.dataset -> LazyLLMDataset.dataset -> HfDataset.
    wrapped = RecipePacks()
    hf = _FakeHFDataset([[10], [20], [30], [40], [50], [60]])
    wrapped.dataset = _FakeLazyWrapper(_FakeLazyWrapper(hf))
    planner = _make_planner(wrapped, config=_cfg())
    assert planner.policy is DPRebalancePolicy.REPACK
    assert planner.dataset is not wrapped


def test_planner_fails_fast_on_corrupted_materialized_packing_params() -> None:
    bad = MaterializedRows()
    bad._rows = [(128, [0, 60, 40], 0), (128, [0, 128], 0)]
    with pytest.raises(ValueError, match="strictly increasing"):
        _make_planner(bad, rank_block=1)

    empty_seg = MaterializedRows()
    empty_seg._rows = [(128, [0, 128], 128), (128, [0, 128], 0)]
    with pytest.raises(ValueError, match="no non-padding segments"):
        _make_planner(empty_seg, rank_block=1)


def test_policy_resolution_matrix() -> None:
    # 1. Recipe dataset with drop_last=True, allow_repack=True -> REPACK
    recipe = RecipePacks()
    planner = _make_planner(recipe)
    assert planner.policy is DPRebalancePolicy.REPACK
    assert planner.dataset is not recipe

    # 2. Unreferenced filtered source rows still allow REPACK.
    filtered = RecipePacks()
    filtered.dataset = {"lengths": [[10], [20], [30], [40], [50], [60], [999]]}
    planner_filtered = _make_planner(filtered)
    assert planner_filtered.policy is DPRebalancePolicy.REPACK

    # 3. Tuple packed_length is converted to a mutable list on shallow copy -> REPACK
    tuple_len = RecipePacks()
    tuple_len.packed_length = (30, 30, 90, 60)
    planner_tuple = _make_planner(tuple_len)
    assert planner_tuple.policy is DPRebalancePolicy.REPACK
    assert isinstance(planner_tuple.dataset.packed_length, list)
    assert isinstance(tuple_len.packed_length, tuple)

    # 4. drop_last=False or allow_repack=False -> REASSIGN
    for kwargs in ({"drop_last": False}, {"allow_repack": False}):
        p = _make_planner(recipe, **kwargs)
        assert p.policy is DPRebalancePolicy.REASSIGN
        assert p.dataset is recipe

    # 5. Materialized packed dataset -> REASSIGN (never touches input_ids)
    mat = MaterializedRows()
    p_mat = _make_planner(mat)
    assert p_mat.policy is DPRebalancePolicy.REASSIGN
    assert p_mat.dataset is mat

    # 6. ConcatDataset / Subset wrappers -> REASSIGN
    concat = ConcatDataset([RecipePacks(), RecipePacks()])
    p_concat = _make_planner(concat)
    assert p_concat.policy is DPRebalancePolicy.REASSIGN
    assert p_concat.dataset is concat

    subset = Subset(RecipePacks(), [0, 1, 2, 3])
    p_sub = _make_planner(subset)
    assert p_sub.policy is DPRebalancePolicy.REASSIGN
    assert p_sub.dataset is subset


# ---------------------------------------------------------------------------
# Microstep-tiered repacking, minimal proportional slack, and commit isolation
# ---------------------------------------------------------------------------


def test_tiered_repack_clusters_long_segments_in_early_tiers() -> None:
    # 2 microsteps (ga=2) x 2 DP ranks (dp_size=2) = 4 packs of capacity 100.
    # Four 50-token long segments + eight 25-token short segments (total=400).
    # Tiered packing concentrates all four 50-token segments into tier 0
    # ([50, 50] and [50, 50]), leaving tier 1 with purely short segments
    # ([25, 25, 25, 25] x 2), avoiding spreading long segments across all 4 packs.
    items = [(i, 50, 50.0**2) for i in range(4)] + [
        (4 + i, 25, 25.0**2) for i in range(8)
    ]
    bins = _WindowRepacker._pack_with_minimal_slack(
        items, pack_count=4, capacity=100, dp_size=2, ga=2
    )
    assert bins is not None
    assert len(bins) == 4
    long_counts = sorted(sum(1 for _, sz, _ in b if sz == 50) for b in bins)
    assert long_counts == [0, 0, 2, 2]
    assert sorted(seg for b in bins for seg, _, _ in b) == list(range(12))


def test_tiered_repack_spills_from_outlier_bin_to_equalize_tier_cost() -> None:
    # 2 microsteps (ga=2) x 2 DP ranks (dp_size=2) = 4 packs of capacity 100.
    # One 80-token outlier (cost 7200) vs two 50-token segments (cost 6000,
    # full at 100 tokens), plus 20-token items totaling 340 tokens. Compact
    # tiered packing stuffs a 20-token item into the already-heavier outlier
    # bin (100 tokens, cost 7800); cost-equalized spilling sees the lighter
    # peer bin is full and spills remaining items to tier 1 instead.
    sizes = [80, 50, 50, 20, 20, 20, 20, 20, 20, 20, 20]
    items = [(i, sz, 10.0 * sz + float(sz * sz)) for i, sz in enumerate(sizes)]
    by_cost = sorted(items, key=lambda item: (-item[2], -item[1], item[0]))

    compact = _WindowRepacker._pack_tiered(by_cost, dp_size=2, ga=2, capacity=100)
    equalized = _WindowRepacker._pack_with_minimal_slack(
        items, pack_count=4, capacity=100, dp_size=2, ga=2
    )
    assert compact is not None and equalized is not None
    assert sorted(seg for b in equalized for seg, _, _ in b) == list(range(len(sizes)))

    def tier0_spread(bins: list[list[tuple[int, int, float]]]) -> float:
        ordered = sorted(bins, key=lambda b: -sum(c for _, _, c in b))
        c0 = sum(c for _, _, c in ordered[0])
        c1 = sum(c for _, _, c in ordered[1])
        return c0 - c1

    assert tier0_spread(equalized) < tier0_spread(compact)
    outlier_bin = next(b for b in equalized if any(sz == 80 for _, sz, _ in b))
    assert sum(sz for _, sz, _ in outlier_bin) == 80


def test_repack_preserves_segments_capacity_and_base_dataset() -> None:
    base = RecipePacks()
    planner = _make_planner(base, config=_cfg())
    assert planner.policy is DPRebalancePolicy.REPACK

    planned = planner.plan_epoch([[0, 1], [2, 3]])
    assert sorted(x for row in planned for x in row) == [0, 1, 2, 3]
    recipe = planner.dataset.packed_idx
    assert sorted(seg for pack in recipe for seg in pack) == [0, 1, 2, 3, 4, 5]
    sizes = [10, 20, 30, 40, 50, 60]
    assert all(sum(sizes[seg] for seg in pack) <= 100 for pack in recipe)
    assert planner.dataset.packing_length == base.packing_length
    assert base.packed_idx == [[0, 1], [2], [3, 4], [5]]

    snapshot = [list(pack) for pack in recipe]
    assert planner.plan_epoch([[0, 1], [2, 3]]) == planned
    assert planner.dataset.packed_idx == snapshot


def test_minimal_auto_slack_repacks_tight_window_within_one_percent() -> None:
    # Tight 100%-full window (capacity=1000, 4 packs of 1000 tokens each) where
    # 0% slack LPT is infeasible, while <= 1% proportional slack (<= 1010) succeeds.
    ds = RecipePacks()
    lengths = [600, 400, 505, 495, 504, 496, 200, 200, 200, 200, 200]
    ds.dataset = {"lengths": [[n] for n in lengths]}
    ds.packed_idx = [[0, 1], [2, 3], [4, 5], [6, 7, 8, 9, 10]]
    ds.packed_length = [1000, 1000, 1000, 1000]
    ds.packing_length = 1000

    planner = _make_planner(
        ds, flops_cls=_PureQuadraticFlops, dp_size=4, batch_size=1, rank_block=1
    )
    planned = planner.plan_epoch([[0], [1], [2], [3]])
    assert sorted(x for row in planned for x in row) == [0, 1, 2, 3]
    assert sorted(seg for p in planner.dataset.packed_idx for seg in p) == list(
        range(len(lengths))
    )
    assert planner.dataset.packing_length <= 1010
    assert all(
        sum(lengths[seg] for seg in p) <= planner.dataset.packing_length
        for p in planner.dataset.packed_idx
    )


def test_over_capacity_original_pack_falls_back_cleanly() -> None:
    tight = FiveSixties()
    planner = _make_planner(
        tight, config=_cfg(), dp_size=4, batch_size=1, rank_block=1
    )
    planned = planner.plan_epoch([[0], [1], [2], [3]])
    assert sorted(x for row in planned for x in row) == [0, 1, 2, 3]
    assert planner.dataset.packed_idx == [[0], [1], [2], [3, 4]]
    assert planner.dataset.packing_length == 100


def test_worse_repack_is_not_committed() -> None:
    base = _WorseRepackWindow()
    planner = _make_planner(
        base,
        config=_cfg(),
        flops_cls=_PureQuadraticFlops,
        dp_size=2,
        batch_size=1,
        rank_block=2,
    )
    planned = planner.plan_epoch([[0, 1], [2, 3]])
    assert planner.dataset.packed_idx == [[1, 2], [0, 4], [3], [5, 6]]
    assert sorted(x for row in planned for x in row) == [0, 1, 2, 3]


def test_ffd_fallback_splits_even_cost_bins_instead_of_failing_on_empty_bins() -> None:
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
    max_bin_cost = max(sum(cost for _, _, cost in members) for members in bins)
    assert max_bin_cost <= 2600.0

    # Adversarial for LPT: cap=100, 3 packs, [65, 65, 35, 35, 34, 34, 32] (sum=300).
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
    solved = _WindowRepacker._pack_with_minimal_slack(adv, 3, 100, dp_size=3, ga=1)
    assert solved is not None
    assert len(solved) == 3
    assert all(sum(sz for _, sz, _ in b) <= 101 for b in solved)
    assert sorted(seg for b in solved for seg, _, _ in b) == list(range(7))


# ---------------------------------------------------------------------------
# Cross-DP reassignment, spread/makespan, and SGD equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("flops_cls", "model_cfg"),
    [
        (DenseLLMFlops, _dense_config()),
        (BailingMoeV3VLFlops, _bailing_vl_config()),
        (Qwen3_5MoeFlops, _qwen35_moe_config()),
    ],
)
def test_planner_balances_skewed_step_across_model_recipes(
    flops_cls: type[BaseModelFlops], model_cfg: PretrainedConfig
) -> None:
    ds = RecipePacks()
    ds.dataset = {"lengths": [[n * 1024] for n in range(1, 17)]}
    ds.packed_idx = [[i] for i in range(16)]
    ds.packing_length = 32768

    planner = _make_planner(
        ds,
        flops_cls=flops_cls,
        model_config=model_cfg,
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

    assert planner._scorer is not None
    score = planner._scorer.score_segment
    orig_loads = [sum(score((i + 1) * 1024) for i in row) for row in original]
    new_loads = [sum(score((i + 1) * 1024) for i in row) for row in planned]
    assert max(new_loads) < max(orig_loads)

    def spread(blocks: list[list[int]]) -> float:
        return max(
            max(score((row[k] + 1) * 1024) for row in blocks)
            - min(score((row[k] + 1) * 1024) for row in blocks)
            for k in range(4)
        )

    assert spread(planned) < spread(original)


def test_balancer_never_worsens_microstep_wait_or_makespan() -> None:
    rng = random.Random(71)
    for _ in range(40):
        lengths = [rng.randint(128, 131072) for _ in range(32)]
        ds = RecipePacks()
        ds.dataset = {"lengths": [[n] for n in lengths]}
        ds.packed_idx = [[i] for i in range(32)]
        ds.packing_length = 131072

        planner = _make_planner(
            ds,
            dp_size=8,
            batch_size=1,
            rank_block=4,
            allow_repack=False,
        )
        original = [list(range(rank * 4, (rank + 1) * 4)) for rank in range(8)]
        planned = planner.plan_epoch(original)

        assert planner._scorer is not None
        sc = planner._scorer.score_segment
        orig_wait = sum(max(sc(lengths[row[k]]) for row in original) for k in range(4))
        new_wait = sum(max(sc(lengths[row[k]]) for row in planned) for k in range(4))
        orig_makespan = max(sum(sc(lengths[i]) for i in row) for row in original)
        new_makespan = max(sum(sc(lengths[i]) for i in row) for row in planned)
        assert new_wait <= orig_wait + 1e-6
        assert new_makespan <= orig_makespan + 1e-6


def test_optimizer_update_equivalence() -> None:
    torch.manual_seed(42)
    x = torch.randn(32, 5, dtype=torch.float64)
    target = torch.randn(32, 3, dtype=torch.float64)
    first = torch.nn.Linear(5, 3, dtype=torch.float64)
    second = torch.nn.Linear(5, 3, dtype=torch.float64)
    second.load_state_dict(first.state_dict())

    ds = RecipePacks()
    ds.dataset = {"lengths": [[(i + 1) * 64] for i in range(32)]}
    ds.packed_idx = [[i] for i in range(32)]
    ds.packing_length = 4096
    planner = _make_planner(
        ds, dp_size=8, batch_size=1, rank_block=4, allow_repack=False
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
    planner = _make_planner(RecipePacks())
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
    ds.dataset = {"lengths": [[rng.randint(128, 131072)] for _ in range(193)]}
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
        planner = _make_planner(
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
                _make_planner(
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
    ds = RecipePacks()
    ds.dataset = {
        "lengths": [[40], [40], [10], [10], [50], [50], [60], [60], [60], [60], [60]]
    }
    ds.packed_idx = [
        [0, 4], [1, 5], [2], [3],
        [6], [7], [8], [9, 10],
    ]
    ds.packing_length = 100

    planner = _make_planner(
        ds,
        config=_cfg(),
        flops_cls=_PureQuadraticFlops,
        dp_size=2,
        batch_size=1,
        rank_block=2,
    )
    planner.plan_epoch([[0, 1, 4, 5], [2, 3, 6, 7]])
    assert planner.dataset.packed_idx[:4] != ds.packed_idx[:4]
    assert planner.dataset.packed_idx[4:] == ds.packed_idx[4:]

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
        planner = _make_planner(
            base_dataset,
            flops_cls=_PureQuadraticFlops,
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
    def make_fake_engine(enabled: bool, *, with_model: bool = True):
        engine = object.__new__(TorchTurboEngine)
        engine.config = EngineConfig(
            dp_rebalance=DPRebalanceConfig(enabled=enabled), gbs=4
        )
        engine.backend = SimpleNamespace(
            get_dp_info=lambda: {"dp_size": 2, "dp_rank": 0},
            get_sp_info=lambda: {"sp_size": 1, "sp_rank": 0},
        )
        engine.model = (
            SimpleNamespace(
                get_flops_class=lambda: DenseLLMFlops,
                config=_dense_config(),
            )
            if with_model
            else None
        )
        return engine

    ds = RecipePacks()
    with patch("torch.distributed.get_world_size", return_value=2), patch(
        "torch.distributed.get_rank", return_value=0
    ):
        # Disabled: no planner created, original dataset passed directly.
        dl_off = make_fake_engine(False, with_model=False).create_dataloader(
            ds, batch_size=1, pin_memory=False
        )
        assert dl_off.sampler.rebalance_planner is None
        assert dl_off.dataset is ds

        # Enabled without initialized model raises RuntimeError.
        with pytest.raises(RuntimeError, match="engine.model"):
            make_fake_engine(True, with_model=False).create_dataloader(
                ds, batch_size=1, pin_memory=False
            )

        # Enabled: planner created with model's flops_cls & config.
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
