"""Model metadata registry and lazy model resolution.

Every registration path produces the same :class:`TurboModelSpec`.  Registry
entries retain an opaque origin for conflict diagnostics, while all model
behavior is derived from the spec.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from pkgutil import iter_modules
from types import MappingProxyType
from typing import Any, Literal, Mapping

from ..engine.plugins import ModelPlugin, Plugin, PluginConsumer
from ..logging import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ImportRef:
    """A stable, serializable deferred import target.

    Model plugin registration happens before the real modeling implementation is
    needed.  Keeping a ``module.attr`` reference rather than a class lets
    framework adapters list model metadata without eagerly importing model code.
    """

    module: str
    attr: str

    def load(self) -> Any:
        module = importlib.import_module(self.module)
        value: Any = module
        for attr in self.attr.split("."):
            try:
                value = getattr(value, attr)
            except AttributeError as exc:
                raise ImportError(
                    f"Cannot import {self.attr!r} from {self.module!r}."
                ) from exc
        return value


@dataclass(frozen=True, slots=True)
class TurboModelSpec:
    """Metadata needed to expose a model before loading its implementation.

    The spec is identical for builtin models and plugins; registry entry origin,
    not spec fields, describes where a descriptor came from.
    """

    name: str
    model_type: str
    model_cls: ImportRef
    config_cls: ImportRef | None = None
    auto_class: ImportRef | None = None
    modality: Literal["text", "vlm"] = "text"
    is_diffusion_model: bool = False
    integrations: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({}),
        compare=True,
    )
    metadata: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}),
        compare=True,
    )


ModelSpec = TurboModelSpec


@dataclass(frozen=True, slots=True)
class _ModelRegistryEntry:
    spec: TurboModelSpec
    origin: tuple[str, str]


_MODELS: dict[str, _ModelRegistryEntry] = {}
_MODELS_BY_TYPE: dict[str, str] = {}


def _spec_from_builtin(
    name: str,
    model_cls: type,
    config_cls: type | None,
    auto_class: type | None,
) -> TurboModelSpec:
    """Build metadata for a model already imported through the builtin path."""
    from .base import TurboVLMModel

    model_module = importlib.import_module(model_cls.__module__)
    model_dir = Path(getattr(model_module, "__file__")).resolve().parent
    package = model_cls.__module__.removesuffix(".model")
    integrations: dict[str, str] = {}
    if (model_dir / "swift_template.py").is_file():
        integrations["msswift"] = f"{package}.swift_template"
    if (model_dir / "lf_template.py").is_file():
        integrations["llamafactory_v0"] = f"{package}.lf_template"

    return TurboModelSpec(
        name=name,
        model_type=name,
        model_cls=ImportRef(model_cls.__module__, model_cls.__qualname__),
        config_cls=(
            ImportRef(config_cls.__module__, config_cls.__qualname__)
            if config_cls is not None
            else None
        ),
        auto_class=(
            ImportRef(auto_class.__module__, auto_class.__qualname__)
            if auto_class is not None
            else None
        ),
        modality="vlm" if issubclass(model_cls, TurboVLMModel) else "text",
        is_diffusion_model=bool(getattr(model_cls, "is_diffusion_model", False)),
        integrations=integrations,
    )


def _register_hf_auto_class(spec: TurboModelSpec) -> None:
    """Install the HuggingFace mappings requested by a model spec.

    A config-only registration keeps deferred model implementations lazy.  A
    spec that also provides an AutoClass intentionally requests the full
    AutoClass mapping and may import the model class.
    """
    if spec.config_cls is None:
        return
    try:
        config_cls = spec.config_cls.load()
        from transformers import AutoConfig

        AutoConfig.register(spec.model_type, config_cls, exist_ok=True)

        if spec.auto_class is not None:
            auto_class = spec.auto_class.load()
            model_cls = spec.model_cls.load()
            auto_class.register(config_cls, model_cls, exist_ok=True)
        logger.debug("Registered %r with HuggingFace AutoClass", spec.model_type)
    except Exception:
        logger.debug(
            "Failed to register %r with HuggingFace AutoClass",
            spec.model_type,
            exc_info=True,
        )


def _checked_resolve(spec: TurboModelSpec) -> type:
    from transformers import PreTrainedModel

    from .base import TurboModel, TurboVLMModel

    model_cls = spec.model_cls.load()
    if not isinstance(model_cls, type) or not issubclass(model_cls, TurboModel):
        raise TypeError(
            f"Model spec {spec.name!r} must resolve to a TurboModel subclass; got {model_cls!r}."
        )
    if not issubclass(model_cls, PreTrainedModel):
        raise TypeError(
            f"Model spec {spec.name!r} resolves to {model_cls.__name__}, "
            "which is not a transformers.PreTrainedModel."
        )
    expected = TurboVLMModel if spec.modality == "vlm" else TurboModel
    if not issubclass(model_cls, expected):
        raise TypeError(
            f"Model spec {spec.name!r} declares modality {spec.modality!r}, "
            f"but its class is not a {expected.__name__} subclass."
        )
    if getattr(model_cls, "is_diffusion_model", False) != spec.is_diffusion_model:
        raise TypeError(
            f"Model spec {spec.name!r} is_diffusion_model declaration is "
            f"{spec.is_diffusion_model}, but the resolved class disagrees."
        )
    return model_cls


def register_model(
    name: str,
    config_cls: type | None = None,
    auto_class: type | None = None,
    exist_ok: bool = True,
):
    """Class decorator for builtin models.

    The decorator keeps the old class-registration API while storing the same
    metadata shape used by plugin models.
    """

    def decorator(model_cls: type) -> type:
        spec = _spec_from_builtin(name, model_cls, config_cls, auto_class)
        register_model_spec(spec, origin=("builtin", name), allow_replace=True)
        return model_cls

    return decorator


def register_model_spec(
    spec: TurboModelSpec,
    *,
    origin: tuple[str, str],
    allow_replace: bool = False,
) -> TurboModelSpec:
    """Register model metadata once per unique spec.

    ``origin`` is diagnostic metadata and never selects behavior.  ``allow_replace``
    is an explicit registration policy used by the legacy decorator path.
    """
    if not isinstance(spec, TurboModelSpec):
        raise TypeError("spec must be a TurboModelSpec.")
    if not spec.name or not spec.model_type:
        raise ValueError("TurboModelSpec.name and model_type must be non-empty.")
    if spec.modality not in ("text", "vlm"):
        raise ValueError("TurboModelSpec.modality must be 'text' or 'vlm'.")
    if not isinstance(spec.model_cls, ImportRef):
        raise TypeError("TurboModelSpec.model_cls must be an ImportRef.")
    for field_name in ("config_cls", "auto_class"):
        ref = getattr(spec, field_name)
        if ref is not None and not isinstance(ref, ImportRef):
            raise TypeError(f"TurboModelSpec.{field_name} must be an ImportRef or None.")

    resolved_spec = spec
    existing_name = _MODELS.get(spec.name)
    existing_type = _MODELS.get(_MODELS_BY_TYPE.get(spec.model_type, ""))

    for existing in (existing_name, existing_type):
        if existing is None:
            continue
        if existing.spec != resolved_spec:
            if not allow_replace:
                raise ValueError(
                    f"Duplicate model registration {spec.name!r}: existing origin={existing.origin}, "
                    f"new origin={origin!r}."
                )
            continue
        if existing.origin == origin:
            # The same descriptor can be consumed by a launcher and again by the engine.
            return resolved_spec
        if not allow_replace:
            raise ValueError(
                f"Duplicate model registration {spec.name!r}: existing origin={existing.origin}, "
                f"new origin={origin!r}."
            )

    entry = _ModelRegistryEntry(resolved_spec, origin)
    if not allow_replace:
        # Lookups already confirmed there is no name/type conflict.
        _MODELS[spec.name] = entry
        _MODELS_BY_TYPE[spec.model_type] = spec.name
    else:
        # Legacy decorator path may replace a prior builtin registration.  Drop
        # stale reverse mappings before installing the replacement, and evict a
        # different model occupying the requested model_type.
        for stored_type, stored_name in list(_MODELS_BY_TYPE.items()):
            if stored_name == spec.name:
                del _MODELS_BY_TYPE[stored_type]
        old_name_for_type = _MODELS_BY_TYPE.get(spec.model_type)
        if old_name_for_type is not None and old_name_for_type != spec.name:
            _MODELS.pop(old_name_for_type, None)
        _MODELS[spec.name] = entry
        _MODELS_BY_TYPE[spec.model_type] = spec.name
    logger.debug("Registered model %r from %r", spec.name, origin)
    _register_hf_auto_class(resolved_spec)
    return resolved_spec


def unregister_model_spec(spec: TurboModelSpec, origin: tuple[str, str]) -> None:
    """Remove an exact registration; used by plugin consumers during teardown."""
    entry = _MODELS.get(spec.name)
    if entry is None or entry.spec != spec or entry.origin != origin:
        return
    del _MODELS[spec.name]
    if _MODELS_BY_TYPE.get(spec.model_type) == spec.name:
        del _MODELS_BY_TYPE[spec.model_type]


def _entry_for(name_or_type: str) -> _ModelRegistryEntry | None:
    name = _MODELS_BY_TYPE.get(name_or_type, name_or_type)
    return _MODELS.get(name)


def get_model_spec(name_or_type: str) -> TurboModelSpec | None:
    entry = _entry_for(name_or_type)
    return entry.spec if entry is not None else None


def get_all_model_specs() -> dict[str, TurboModelSpec]:
    return {name: entry.spec for name, entry in _MODELS.items()}


def get_model(name: str) -> type | None:
    """Legacy API: return the resolved model class (may import plugin model code)."""
    entry = _entry_for(name)
    if entry is None:
        return None
    return resolve_model(entry.spec.name)


def resolve_model(name_or_type: str) -> type:
    """Load and validate a model class without mutating the registry."""
    entry = _entry_for(name_or_type)
    if entry is None:
        raise LookupError(f"No registered model for {name_or_type!r}.")
    return _checked_resolve(entry.spec)


def get_all_models() -> dict[str, type]:
    """Return all resolved classes (legacy/eager API).

    New framework adapter code should use :func:`get_all_model_specs`; plugins
    then stay import-deferred until a user selects that model.
    """
    return {name: resolve_model(name) for name in _MODELS}


class ModelPluginConsumer(PluginConsumer):
    """Contribute ModelPlugin descriptors to the unified model registry."""

    def __init__(self) -> None:
        self._registrations: dict[str, tuple[TurboModelSpec, tuple[str, str]]] = {}

    def matches(self, plugin: Plugin) -> bool:
        return isinstance(plugin, ModelPlugin)

    def consume(self, plugin: Plugin) -> None:
        if not isinstance(plugin, ModelPlugin):
            raise TypeError("Expected a ModelPlugin.")
        plugin_name = str(type(plugin).plugin_name)
        if not plugin_name:
            raise ValueError("ModelPlugin must have a non-empty plugin_name.")
        specs = list(plugin.get_model_specs())
        if not specs:
            raise ValueError(f"Model plugin {plugin_name!r} returned no TurboModelSpec.")
        origin = ("plugin", plugin_name)
        try:
            for spec in specs:
                register_model_spec(
                    spec,
                    origin=origin,
                    allow_replace=False,
                )
                self._registrations[spec.name] = (spec, origin)
        except Exception:
            # A multi-spec plugin is consumed atomically: if any descriptor is
            # rejected, undo the descriptors this consumer already installed.
            self.rollback()
            raise

    def rollback(self) -> None:
        """Remove only the specs registered by this consumer."""
        for spec, origin in reversed(self._registrations.values()):
            unregister_model_spec(spec, origin)
        self._registrations.clear()




def clear_model_registry() -> None:
    """Clear all model registrations; intended for tests and explicit restart."""
    _MODELS.clear()
    _MODELS_BY_TYPE.clear()


def _register_builtins() -> None:
    """Auto-discover and register built-in models."""
    package_dir = Path(__file__).resolve().parent
    for _, module_name, is_pkg in iter_modules([str(package_dir)]):
        if is_pkg and module_name != "modules":
            model_file = package_dir / module_name / "model.py"
            if model_file.is_file():
                try:
                    importlib.import_module(
                        f".{module_name}.model", package=__package__
                    )
                except Exception as e:
                    logger.warning_rank0("Failed to load model %r: %s", module_name, e)


__all__ = [
    "ImportRef",
    "ModelPluginConsumer",
    "ModelSpec",
    "TurboModelSpec",
    "clear_model_registry",
    "get_all_model_specs",
    "get_all_models",
    "get_model",
    "get_model_spec",
    "register_model",
    "register_model_spec",
    "unregister_model_spec",
    "resolve_model",
]
