"""FSDP-specific parallel plan and module specifications."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from dataclasses import replace as dataclass_replace
from enum import Enum
from typing import TYPE_CHECKING, Any

from ..engine.utils import match_fqn
from ..logging import get_logger
from .parallel import ParallelPlan

_logger = get_logger(__name__)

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
        The parameter/tensor placement definition.
    no_shard:
        Whether to skip FSDP sharding for this module completely.
    standalone_world_shard:
        Whether to shard this module as a standalone FSDP unit on the world mesh.
    activation_checkpoint:
        Whether to apply whole-module activation checkpointing to this module.
    replace_module:
        A callable to replace the matched module. Signature: `(original_module, **kwargs) -> nn.Module`
    module_kwargs:
        Keyword arguments to pass to the `replace_module` callable.
    vision_balance:
        Media balancing mode and the model's input/output adapter. Hooks are
        installed only when the resolved spec has a mode. Non-None fields in
        a partial spec override the corresponding model defaults.
    """

    placement: FSDPPlacementSpec | None = None
    no_shard: bool = False
    standalone_world_shard: bool = False
    activation_checkpoint: bool = False
    replace_module: Any | None = None
    module_kwargs: dict[str, Any] = field(default_factory=dict)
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

    def _summary(self) -> dict[str, Any]:
        """Return a JSON/log-friendly summary of the configured fields."""
        placement = self.placement
        replace_module = self.replace_module
        vision = self.vision_balance
        return {
            "activation_checkpoint": self.activation_checkpoint,
            "no_shard": self.no_shard,
            "standalone_world_shard": self.standalone_world_shard,
            "mesh": None if placement is None else (placement.mesh_dim or "world"),
            "replace_module": (
                None
                if replace_module is None
                else getattr(replace_module, "__name__", repr(replace_module))
            ),
            "vision_balance": None if vision is None else vision.mode,
        }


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
        spec_fields = [f.name for f in fields(FSDPPlanSpec)]
        plan_entries = {}
        for fqn, spec_d in (data.get("plan") or {}).items():
            # Missing fields must remain None so partial plans inherit model defaults.
            spec_kwargs = {**dict.fromkeys(spec_fields), **spec_d}
            placement_d = spec_kwargs["placement"]
            if isinstance(placement_d, Mapping):
                spec_kwargs["placement"] = FSDPPlacementSpec(**placement_d)
            vision_d = spec_kwargs["vision_balance"]
            if vision_d is not None:
                mode = vision_d.get("mode")
                spec_kwargs["vision_balance"] = VisionBalanceSpec(**{
                    **vision_d,
                    "mode": VisionBalanceMode(mode) if mode is not None else None,
                })
            plan_entries[fqn] = FSDPPlanSpec(**spec_kwargs)
        return cls(**{**data, "plan": plan_entries})

    def resolve(self, fqn: str) -> FSDPPlanSpec | None:
        """Return the first-match spec within this plan only."""
        for pattern, spec in self.plan.items():
            if match_fqn(pattern, fqn):
                return spec if isinstance(spec, FSDPPlanSpec) else None
        return None

    @staticmethod
    def merge(
        base: FSDPPlanSpec | None, override: FSDPPlanSpec
    ) -> FSDPPlanSpec:
        """Apply non-``None`` fields of *override* on top of *base*."""
        if base is None:
            return override
        if not isinstance(base, FSDPPlanSpec):
            raise TypeError(f"Cannot override non-FSDPPlanSpec base: {base!r}")

        values: dict[str, Any] = {}
        for spec_field in fields(override):
            value = getattr(override, spec_field.name)
            if value is None:
                continue
            if spec_field.name == "vision_balance":
                base_vision = base.vision_balance
                if base_vision is not None:
                    value = VisionBalanceSpec(
                        mode=value.mode if value.mode is not None else base_vision.mode,
                        io=value.io if value.io is not None else base_vision.io,
                    )
            values[spec_field.name] = value
        return dataclass_replace(base, **values)


@dataclass(frozen=True, slots=True)
class _ResolvedFSDPPlan:
    """Effective per-FQN plan produced after model preparation."""

    modules: Mapping[str, FSDPPlanSpec]
    parameters: Mapping[str, FSDPPlanSpec]

    def log_effective_plan(self, logger: Any | None = None) -> None:
        """Format and log the effective per-module plan on rank zero."""
        log = logger or _logger
        entries = [(fqn, spec._summary()) for fqn, spec in self.modules.items()]
        compressed = self._compress_fqn_runs(entries)
        if not compressed:
            return
        for start in range(0, len(compressed), 20):
            log.info_rank0(
                "Effective parallel plan: %s",
                "; ".join(compressed[start : start + 20]),
            )

    @staticmethod
    def _fqn_trie(fqns: list[str]) -> dict[str, Any]:
        """Build a segment trie, normalizing numeric segments for ordering."""
        root: dict[str, Any] = {"children": {}}
        for fqn in fqns:
            children = root["children"]
            for segment in fqn.split(".") if fqn else ():
                children = children.setdefault(segment, {"children": {}})["children"]
        return root

    @classmethod
    def _serialize_fqn_trie(cls, node: dict[str, Any]) -> list[str]:
        """Serialize a trie, collapsing consecutive numeric runs at any depth."""
        cached = node.get("serialized")
        if cached is not None:
            return cached
        children = node["children"]
        if not children:
            node["serialized"] = [""]
            return [""]
        non_numeric = sorted(k for k in children if not k.isdigit())
        numeric = sorted((k for k in children if k.isdigit()), key=int)

        output: list[str] = []
        for key in non_numeric:
            for suffix in cls._serialize_fqn_trie(children[key]):
                output.append(key if suffix == "" else f"{key}.{suffix}")

        idx = 0
        while idx < len(numeric):
            suffixes = tuple(cls._serialize_fqn_trie(children[numeric[idx]]))
            end = idx
            while (
                end + 1 < len(numeric)
                and int(numeric[end + 1]) == int(numeric[end]) + 1
                and tuple(cls._serialize_fqn_trie(children[numeric[end + 1]])) == suffixes
            ):
                end += 1
            if end == idx:
                label = numeric[idx]
            else:
                label = f"[{numeric[idx]}~{numeric[end]}]"
            for suffix in suffixes:
                output.append(label if suffix == "" else f"{label}.{suffix}")
            idx = end + 1
        node["serialized"] = output
        return output

    @staticmethod
    def _compressed_fqn_sort_key(fqn: str) -> tuple[tuple[int, Any], ...]:
        """Numeric-aware ordering for compressed labels (``[0~9]`` sorts by start)."""
        first_index = re.sub(r"\[(\d+)~\d+\]", r"\1", fqn)
        return tuple(
            (1, int(segment)) if segment.isdigit() else (0, segment)
            for segment in re.findall(r"\d+|\D+", first_index)
        )

    @classmethod
    def _compress_fqn_runs(
        cls, entries: list[tuple[str, dict[str, Any]]]
    ) -> list[str]:
        """Group effective specs, then merge numeric FQN runs inside each group."""
        groups: dict[tuple[tuple[str, Any], ...], list[str]] = {}
        for fqn, summary in entries:
            groups.setdefault(tuple(summary.items()), []).append(fqn)

        lines: list[str] = []
        for summary_items, fqns in groups.items():
            compressed = cls._serialize_fqn_trie(cls._fqn_trie(fqns))
            compressed = ["<root>" if fqn == "" else fqn for fqn in compressed]
            compressed.sort(key=cls._compressed_fqn_sort_key)
            lines.append(f"{', '.join(compressed)} -> {dict(summary_items)}")
        return lines
