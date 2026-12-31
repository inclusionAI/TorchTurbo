"""Unit tests for FSDP parallel plan spec semantics."""

import os
import sys
import types

os.environ.setdefault("TORCH_TURBO_DISABLE", "1")

if "grouped_gemm" not in sys.modules:  # pragma: no cover - env shim
    _gg = types.ModuleType("grouped_gemm")
    _gg.ops = types.SimpleNamespace()
    sys.modules["grouped_gemm"] = _gg

import pytest

from torchturbo.engine.utils import match_fqn
from torchturbo.parallel import (
    FSDPParallelPlan,
    FSDPPlacementSpec,
    FSDPPlanSpec,
    VisionBalanceMode,
    VisionBalanceSpec,
)


def test_standalone_world_shard_spec_is_valid():
    spec = FSDPPlanSpec(standalone_world_shard=True)

    assert spec.standalone_world_shard is True
    assert spec.no_shard is None
    assert spec.placement is None


@pytest.mark.parametrize("mode", list(VisionBalanceMode))
def test_vision_balance_plan_accepts_spec_with_enum(mode):
    vision_spec = VisionBalanceSpec(mode=mode)
    assert FSDPPlanSpec(vision_balance=vision_spec).vision_balance is vision_spec
    assert vision_spec.mode is mode


@pytest.mark.parametrize("mode", ["patch", "patch_sq", "pixel", True, False])
def test_vision_balance_spec_requires_enum_mode(mode):
    with pytest.raises(TypeError, match="VisionBalanceMode"):
        VisionBalanceSpec(mode=mode)


@pytest.mark.parametrize("value", ["patch", VisionBalanceMode.PATCH, True, {}])
def test_vision_balance_plan_requires_spec(value):
    with pytest.raises(TypeError, match="VisionBalanceSpec"):
        FSDPPlanSpec(vision_balance=value)


def test_vision_balance_spec_defaults_to_disabled():
    spec = VisionBalanceSpec()

    assert spec.mode is None
    assert spec.io is None


def test_no_shard_conflicts_with_standalone_world_shard():
    with pytest.raises(ValueError, match="mutually exclusive"):
        FSDPPlanSpec(no_shard=True, standalone_world_shard=True)


def test_no_shard_conflicts_with_placement():
    with pytest.raises(ValueError, match="mutually exclusive"):
        FSDPPlanSpec(no_shard=True, placement=FSDPPlacementSpec(object(), "world"))


def test_standalone_world_shard_conflicts_with_placement():
    with pytest.raises(ValueError, match="redundant"):
        FSDPPlanSpec(
            standalone_world_shard=True,
            placement=FSDPPlacementSpec(object(), "edp"),
        )


def test_parallel_plan_still_normalizes_tuple_placement_specs():
    plan = FSDPParallelPlan(plan={"layers.*.mlp.experts": (object(), "edp")})

    spec = plan.plan["layers.*.mlp.experts"]
    assert isinstance(spec, FSDPPlanSpec)
    assert isinstance(spec.placement, FSDPPlacementSpec)
    assert spec.placement.mesh_dim == "edp"


def test_parallel_plan_round_trip_preserves_partial_overrides():
    plan = FSDPParallelPlan.from_dict({
        "sp_size": 2,
        "ep_size": 4,
        "tp_size": 2,
        "plan": {"model.visual": {"vision_balance": {"mode": "patch_sq"}}},
    })
    restored = FSDPParallelPlan.from_dict(plan.to_dict())

    assert restored == plan
    assert (restored.sp_size, restored.ep_size, restored.tp_size) == (2, 4, 2)
    spec = restored.plan["model.visual"]
    assert spec.vision_balance.mode is VisionBalanceMode.PATCH_SQ
    assert spec.standalone_world_shard is None
    assert spec.activation_checkpoint is None
    assert spec.module_kwargs is None


def test_from_dict_leaves_absent_sizes_unset_and_keeps_constructor_defaults():
    plan = FSDPParallelPlan.from_dict({"plan": {"model.visual": {}}})

    assert (plan.sp_size, plan.ep_size, plan.tp_size) == (None, None, 1)
    assert FSDPParallelPlan.from_dict(plan.to_dict()) == plan
    assert (FSDPParallelPlan().sp_size, FSDPParallelPlan().ep_size) == (1, 1)


def _plan_with_user_patterns(defaults, user):
    return (
        FSDPParallelPlan.from_dict({"plan": defaults}),
        FSDPParallelPlan.from_dict({"plan": user}),
    )


def _resolve(default_plan, user_plan, fqn):
    base = default_plan.match(fqn)
    override = user_plan.match(fqn)
    if base is None:
        return override[1] if override is not None else None
    return base[1] if override is None else base[1].merge(override[1])


def test_user_pattern_overrides_default_first_match_per_fqn():
    default_plan, user_plan = _plan_with_user_patterns(
        {
            "model.layers.*": {"activation_checkpoint": True},
        },
        {"model.layers.1": {"activation_checkpoint": False}},
    )

    spec = _resolve(default_plan, user_plan, "model.layers.1")
    assert spec.activation_checkpoint is False
    assert spec.replace_module is None

    spec = default_plan.match("model.layers.1")
    assert spec[0] == "model.layers.*"
    assert spec[1].activation_checkpoint is True


def test_user_pattern_keeps_unspecified_default_fields():
    default_plan, user_plan = _plan_with_user_patterns(
        {"model.layers.*.mlp": {"activation_checkpoint": True, "no_shard": True}},
        {"model.layers.*.mlp": {"activation_checkpoint": False}},
    )

    spec = _resolve(default_plan, user_plan, "model.layers.0.mlp")
    assert spec.activation_checkpoint is False
    assert spec.no_shard is True


def test_user_patterns_use_declared_order_first_match():
    default_plan, user_plan = _plan_with_user_patterns(
        {"model.layers.*": {"activation_checkpoint": True}},
        {
            "model.layers.*": {"activation_checkpoint": False},
            "model.layers.1": {"activation_checkpoint": True},
        },
    )

    assert _resolve(default_plan, user_plan, "model.layers.1").activation_checkpoint is False
    assert _resolve(default_plan, user_plan, "model.layers.2").activation_checkpoint is False


def test_user_pattern_without_default_creates_entry():
    default_plan, user_plan = _plan_with_user_patterns(
        {}, {"model.layers.*.attention": {"activation_checkpoint": True}}
    )

    spec = _resolve(default_plan, user_plan, "model.layers.3.attention")
    assert spec.activation_checkpoint is True
    assert _resolve(default_plan, user_plan, "model.layers.3.mlp") is None


def test_match_fqn_star_stays_within_one_segment():
    assert match_fqn(
        "model.layers.*.q_*.weight",
        "model.layers.0.q_proj.weight",
    )
    assert not match_fqn(
        "model.layers.*.weight",
        "model.layers.0.projection.weight",
    )


def test_match_fqn_double_star_crosses_segment_boundaries():
    assert match_fqn(
        "model.layers.**.weight",
        "model.layers.0.attention.q_proj.weight",
    )


def test_parallel_plan_matches_modeling_fqn_only():
    spec = FSDPPlanSpec(no_shard=True)
    plan = FSDPParallelPlan(
        plan={"model.layers.*.projection.weight": spec}
    )

    assert plan.match("model.layers.0.projection.weight") == (
        "model.layers.*.projection.weight",
        spec,
    )
    assert plan.match(
        "base_model.model.model.layers.0.projection.base_layer.weight"
    ) is None


def test_match_returns_the_first_winning_pattern():
    plan = FSDPParallelPlan(
        plan={
            "model.layers.*": FSDPPlanSpec(activation_checkpoint=True),
            "model.layers.1": FSDPPlanSpec(activation_checkpoint=False),
        }
    )

    pattern, spec = plan.match("model.layers.1")

    assert pattern == "model.layers.*"
    assert spec.activation_checkpoint is True


def test_python_built_override_keeps_unspecified_model_defaults():
    """A Python-built spec must not reset model defaults like a YAML one.

    ``FSDPPlanSpec(activation_checkpoint=False)`` leaves every other field
    ``None``, so merging it keeps the model's ``standalone_world_shard`` and
    ``module_kwargs`` instead of silently resetting them.
    """
    base = FSDPPlanSpec(
        standalone_world_shard=True,
        activation_checkpoint=True,
        module_kwargs={"num_experts": 8},
    )
    override = FSDPPlanSpec(activation_checkpoint=False)

    spec = base.merge(override)

    assert spec.activation_checkpoint is False
    assert spec.standalone_world_shard is True
    assert spec.module_kwargs == {"num_experts": 8}
    assert override.module_kwargs is None


def test_vision_balance_override_merges_mode_and_io():
    class IO:
        pass

    base_io, override_io = IO(), IO()
    base = FSDPPlanSpec(
        vision_balance=VisionBalanceSpec(mode=VisionBalanceMode.PATCH, io=base_io)
    )
    mode_only = FSDPPlanSpec(
        vision_balance=VisionBalanceSpec(mode=VisionBalanceMode.PATCH_SQ)
    )
    io_only = FSDPPlanSpec(vision_balance=VisionBalanceSpec(io=override_io))

    spec = base.merge(mode_only)
    assert (spec.vision_balance.mode, spec.vision_balance.io) == (
        VisionBalanceMode.PATCH_SQ,
        base_io,
    )
    spec = base.merge(io_only)
    assert (spec.vision_balance.mode, spec.vision_balance.io) == (
        VisionBalanceMode.PATCH,
        override_io,
    )
    spec = base.merge(FSDPPlanSpec())
    assert spec.vision_balance is base.vision_balance
    spec = FSDPPlanSpec().merge(io_only)
    assert spec.vision_balance is io_only.vision_balance


def test_str_lists_only_configured_fields():
    assert str(FSDPPlanSpec()) == "default"
    assert str(FSDPPlanSpec(activation_checkpoint=True, no_shard=False)) == (
        "activation_checkpoint=True"
    )
    spec = FSDPPlanSpec(
        standalone_world_shard=True,
        replace_module=max,
        vision_balance=VisionBalanceSpec(mode=VisionBalanceMode.PATCH),
    )
    assert str(spec) == (
        "standalone_world_shard=True, replace_module=max, "
        "vision_balance=patch"
    )
