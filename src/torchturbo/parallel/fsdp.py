"""FSDP-specific parallel plan and module specifications."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import TYPE_CHECKING, Any

from ..engine.utils import match_fqn
from .parallel import ParallelPlan

if TYPE_CHECKING:
    from ..models.modules.vision.io import BaseVisionBalanceIO


class VisionBalanceMode(str, Enum):
    """Weight used to distribute whole media across vision encoder ranks."""

    PATCH = "patch"
    PATCH_SQ = "patch_sq"


@dataclass
class VisionBalanceSpec:
    """Configure media balancing and the model's input/output protocol.

    Attributes:
        mode: Media balancing weight, or None to leave balancing disabled in
            the resolved plan. None inherits the model default in an override.
        io: Model-provided input/output adapter. None inherits the model
            adapter in a partial plan override.
    """

    mode: VisionBalanceMode | None = None
    io: BaseVisionBalanceIO | None = None

    def __post_init__(self) -> None:
        if self.mode is not None and not isinstance(self.mode, VisionBalanceMode):
            raise TypeError("VisionBalanceSpec.mode must be a VisionBalanceMode.")

    def merge(self, override: VisionBalanceSpec) -> VisionBalanceSpec:
        """Return this spec with every non-``None`` field of *override* applied."""
        return VisionBalanceSpec(
            mode=self.mode if override.mode is None else override.mode,
            io=self.io if override.io is None else override.io,
        )


@dataclass
class FSDPPlacementSpec:
    """A placement definition optionally tied to a specific mesh dimension for FSDP.

    Attributes
    ----------
    placement:
        The DTensor placement (e.g., ``Shard(0)``, ``Replicate()``).
    mesh_dim:
        Name or index of the sharding mesh dimension (e.g., ``"ep"``).
        If ``None``, the backend decides the default dimension.
    """

    placement: Any
    mesh_dim: str | int | None = None


@dataclass
class FSDPPlanSpec:
    """Unified logical settings for an FSDP module or its layers.

    Attributes
    ----------
    placement:
        The parameter/tensor placement definition, or None to inherit the
        model default in an override.
    no_shard:
        Whether to skip FSDP sharding for this module completely. None
        inherits the model default in an override.
    standalone_world_shard:
        Whether to shard this module as a standalone FSDP unit on the world
        mesh. None inherits the model default in an override.
    activation_checkpoint:
        Whether to apply whole-module activation checkpointing to this module.
        None inherits the model default in an override.
    replace_module:
        A callable to replace the matched module. Signature: `(original_module, **kwargs) -> nn.Module`
    module_kwargs:
        Keyword arguments to pass to the `replace_module` callable, or None
        to inherit the model default in an override.
    vision_balance:
        Media balancing mode and the model's input/output adapter. Hooks are
        installed only when the resolved spec has a mode. Non-None fields in
        a partial spec override the corresponding model defaults.
    """

    placement: FSDPPlacementSpec | None = None
    no_shard: bool | None = None
    standalone_world_shard: bool | None = None
    activation_checkpoint: bool | None = None
    replace_module: Any | None = None
    module_kwargs: dict[str, Any] | None = None
    vision_balance: VisionBalanceSpec | None = None

    def __post_init__(self) -> None:
        if self.vision_balance is not None and not isinstance(
            self.vision_balance, VisionBalanceSpec
        ):
            raise TypeError("FSDPPlanSpec.vision_balance must be a VisionBalanceSpec.")
        if self.no_shard and (
            self.standalone_world_shard or self.placement is not None
        ):
            raise ValueError(
                "FSDPPlanSpec.no_shard is mutually exclusive with "
                "standalone_world_shard and placement."
            )
        if self.standalone_world_shard and self.placement is not None:
            raise ValueError(
                "FSDPPlanSpec.standalone_world_shard is redundant with placement; "
                "use placement for custom mesh sharding."
            )

    def merge(self, override: FSDPPlanSpec) -> FSDPPlanSpec:
        """Return this spec with every non-``None`` field of *override* applied.

        A ``None`` field in *override* means "not configured", so the model
        default is kept. ``vision_balance`` is merged field by field the same
        way.
        """
        if override.vision_balance is None:
            vision_balance = self.vision_balance
        elif self.vision_balance is None:
            vision_balance = override.vision_balance
        else:
            vision_balance = self.vision_balance.merge(override.vision_balance)

        return FSDPPlanSpec(
            placement=(
                self.placement if override.placement is None else override.placement
            ),
            no_shard=self.no_shard if override.no_shard is None else override.no_shard,
            standalone_world_shard=(
                self.standalone_world_shard
                if override.standalone_world_shard is None
                else override.standalone_world_shard
            ),
            activation_checkpoint=(
                self.activation_checkpoint
                if override.activation_checkpoint is None
                else override.activation_checkpoint
            ),
            replace_module=(
                self.replace_module
                if override.replace_module is None
                else override.replace_module
            ),
            module_kwargs=(
                self.module_kwargs
                if override.module_kwargs is None
                else override.module_kwargs
            ),
            vision_balance=vision_balance,
        )

    def __str__(self) -> str:
        parts: list[str] = []
        if self.activation_checkpoint:
            parts.append("activation_checkpoint=True")
        if self.no_shard:
            parts.append("no_shard=True")
        if self.standalone_world_shard:
            parts.append("standalone_world_shard=True")
        if self.placement is not None:
            parts.append(f"mesh={self.placement.mesh_dim or 'world'}")
        if self.replace_module is not None:
            name = getattr(self.replace_module, "__name__", repr(self.replace_module))
            parts.append(f"replace_module={name}")
        if self.vision_balance is not None and self.vision_balance.mode is not None:
            parts.append(f"vision_balance={self.vision_balance.mode.value}")
        return ", ".join(parts) or "default"


@dataclass
class FSDPParallelPlan(ParallelPlan):
    """FSDP-specific parallel plan spanning topologies and placements.

    Attributes
    ----------
    plan:
        FQN pattern to FSDPPlanSpec mapping dictionary.
    sp_size:
        Sequence Parallelism group size.
    ep_size:
        Expert Parallelism group size.
    tp_size:
        Tensor Parallelism group size.
    """

    plan: dict[str, FSDPPlacementSpec | FSDPPlanSpec | Any] = field(
        default_factory=dict
    )
    sp_size: int = 1
    ep_size: int = 1
    tp_size: int = 1

    def __post_init__(self) -> None:
        """Normalize plan values to FSDPPlanSpec/FSDPPlacementSpec."""
        for k, v in list(self.plan.items()):
            if isinstance(v, tuple) and len(v) == 2:
                self.plan[k] = FSDPPlanSpec(
                    placement=FSDPPlacementSpec(placement=v[0], mesh_dim=v[1])
                )
            elif isinstance(v, FSDPPlacementSpec):
                self.plan[k] = FSDPPlanSpec(placement=v)
            elif not isinstance(v, FSDPPlanSpec):
                self.plan[k] = FSDPPlanSpec(placement=FSDPPlacementSpec(placement=v))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the plan schema, keeping replacement kwargs and IO objects typed."""
        plan = copy.deepcopy(self)
        data = {f.name: getattr(plan, f.name) for f in fields(plan)}
        data["plan"] = {}
        for fqn, spec in plan.plan.items():
            spec_d = {f.name: getattr(spec, f.name) for f in fields(spec)}
            for name in ("placement", "vision_balance"):
                value = spec_d[name]
                if value is not None:
                    spec_d[name] = {f.name: getattr(value, f.name) for f in fields(value)}
            data["plan"][fqn] = spec_d
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FSDPParallelPlan:
        """Rebuild a full plan or partial overrides from a dictionary."""
        plan_entries = {}
        for fqn, spec_d in (data.get("plan") or {}).items():
            # Fields absent from the mapping stay None, so a partial plan
            # inherits the model defaults just like a Python-built spec does.
            spec_kwargs = dict(spec_d)
            placement_d = spec_kwargs.get("placement")
            if isinstance(placement_d, Mapping):
                spec_kwargs["placement"] = FSDPPlacementSpec(**placement_d)
            vision_d = spec_kwargs.get("vision_balance")
            if vision_d is not None:
                mode = vision_d.get("mode")
                spec_kwargs["vision_balance"] = VisionBalanceSpec(**{
                    **vision_d,
                    "mode": VisionBalanceMode(mode) if mode is not None else None,
                })
            plan_entries[fqn] = FSDPPlanSpec(**spec_kwargs)
        return cls(**{**data, "plan": plan_entries})

    def match(self, fqn: str) -> tuple[str, FSDPPlanSpec] | None:
        """Return the first matching ``(pattern, spec)`` within this plan."""
        for pattern, spec in self.plan.items():
            if match_fqn(pattern, fqn):
                return (pattern, spec) if isinstance(spec, FSDPPlanSpec) else None
        return None
