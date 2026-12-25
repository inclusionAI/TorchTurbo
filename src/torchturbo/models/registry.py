"""Shared registry for built-in and plugin model classes."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from pkgutil import iter_modules
from typing import Any

from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig

from ..logging import get_logger
from .base import TurboModel, TurboVLMModel


logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TurboModelSpec:
    """A built-in or plugin model and its optional framework hooks."""

    name: str
    model_cls: type[TurboModel]
    auto_class: type = AutoModelForCausalLM
    template_package: str | None = None

    @property
    def config_cls(self) -> type[PretrainedConfig]:
        return self.model_cls.config_class

    @property
    def model_type(self) -> str:
        return self.config_cls.model_type

    @property
    def is_multimodal(self) -> bool:
        return issubclass(self.model_cls, TurboVLMModel)

    def get_module_path(self, name: str) -> str | None:
        """Return the dotted path of a module without importing it."""
        if not self.template_package:
            return None
        return f"{self.template_package}.{name}"


class _ModelRegistrationError(ValueError):
    """Registration failures must stop built-in model discovery."""


# Keyed by both name and model_type; enumerate by name to avoid duplicates.
_MODELS: dict[str, tuple[TurboModelSpec, str]] = {}


def _check_model_keys(keys: Iterable[tuple[str, str]], origin: str) -> None:
    pending: dict[str, str] = {}
    for name, model_type in keys:
        if not name or not model_type:
            raise ValueError("Model name and model_type must be non-empty.")
        for key in dict.fromkeys((name, model_type)):
            existing = _MODELS.get(key)
            if existing is not None:
                spec, source = existing
                raise _ModelRegistrationError(
                    f"Duplicate model registration {name!r}: {key!r} already belongs to "
                    f"{spec.name!r} from {source}, new origin={origin}."
                )
            if key in pending:
                raise _ModelRegistrationError(
                    f"Duplicate model registration {name!r}: {key!r} already belongs to "
                    f"{pending[key]!r} in {origin}."
                )
            pending[key] = name


def validate_model_class(model_cls: Any, model_type: str | None = None) -> None:
    """Validate that ``model_cls`` subclasses both ``TurboModel`` and ``PreTrainedModel``."""
    from transformers import PreTrainedModel

    if not isinstance(model_cls, type) or not issubclass(model_cls, TurboModel):
        context = f" for model_type={model_type!r}" if model_type else ""
        raise TypeError(
            f"TorchTurbo requires a TurboModel subclass. Got {model_cls!r}{context}."
        )
    if not issubclass(model_cls, PreTrainedModel):
        raise TypeError(
            f"{model_cls.__name__} must also inherit transformers.PreTrainedModel."
        )


def _register_models(
    models: list[TurboModelSpec], *, origin: str, exist_ok: bool = True
) -> None:
    """Validate the full batch before installing any Hugging Face mappings."""
    from ..registry import get_all_adapters

    active_adapters = [
        name for name, adapter in get_all_adapters().items() if adapter.is_active
    ]
    if active_adapters:
        names = ", ".join(repr(model.name) for model in models)
        adapters = ", ".join(repr(name) for name in active_adapters)
        raise RuntimeError(
            f"Cannot register model(s) {names} from {origin} after adapter(s) "
            f"{adapters} are already active. Load model plugins before calling "
            "torchturbo.activate()."
        )

    for model in models:
        validate_model_class(model.model_cls)
        config = model.config_cls
        if not isinstance(config, type) or not issubclass(config, PretrainedConfig):
            raise TypeError(f"Model {model.name!r} must set config_class to a PretrainedConfig subclass.")
        if not isinstance(model.auto_class, type):
            raise TypeError(f"Model {model.name!r} must provide an auto_class.")

    keys = [(model.name, model.model_type) for model in models]
    _check_model_keys(keys, origin)

    # HF has no public rollback API. Keep Turbo lookups unchanged until all
    # HF registrations succeed and never remove an earlier plugin's entries.
    for model in models:
        try:
            AutoConfig.register(model.model_type, model.config_cls, exist_ok=exist_ok)
            model.auto_class.register(model.config_cls, model.model_cls, exist_ok=exist_ok)
        except Exception as exc:
            raise _ModelRegistrationError(
                f"HF registration failed for {model.name!r} from {origin}: {exc}"
            ) from exc

    # A custom auto class can itself run a registration callback.
    _check_model_keys(keys, origin)
    for model in models:
        _MODELS[model.name] = _MODELS[model.model_type] = (model, origin)
        logger.debug("Registered model %r from %s", model.name, origin)


def register_model(
    name: str,
    config_cls: type[PretrainedConfig],
    auto_class: type | None = None,
    exist_ok: bool = True,
) -> Callable[[type[TurboModel]], type[TurboModel]]:
    """Decorator that registers a built-in TurboModel class."""

    def decorator(model_cls: type[TurboModel]) -> type[TurboModel]:
        if config_cls is not model_cls.config_class or config_cls.model_type != name:
            raise _ModelRegistrationError(
                f"Model {name!r} must use its declared config_cls with matching model_type."
            )
        model = TurboModelSpec(
            name=name,
            model_cls=model_cls,
            auto_class=AutoModelForCausalLM if auto_class is None else auto_class,
            template_package=sys.modules[model_cls.__module__].__package__,
        )
        origin = f"builtin {model_cls.__module__}.{model_cls.__qualname__}"
        _register_models([model], origin=origin, exist_ok=exist_ok)
        return model_cls

    return decorator


def get_model_spec(name_or_type: str) -> TurboModelSpec | None:
    """Look up a model spec by registered name or config model_type."""
    entry = _MODELS.get(name_or_type)
    return entry[0] if entry is not None else None


def get_all_model_specs() -> dict[str, TurboModelSpec]:
    """Return each registered model once, keyed by name."""
    return {key: model for key, (model, _) in _MODELS.items() if key == model.name}


def iter_model_module_paths(module_name: str) -> Iterator[tuple[str, str]]:
    """Yield each distinct module path with the first model name that uses it."""
    seen: set[str] = set()
    for name, spec in get_all_model_specs().items():
        path = spec.get_module_path(module_name)
        if path is not None and path not in seen:
            seen.add(path)
            yield name, path


def get_model(name: str) -> type[TurboModel] | None:
    """Return the registered model class, or None if unknown."""
    model = get_model_spec(name)
    return model.model_cls if model is not None else None


def get_all_models() -> dict[str, type[TurboModel]]:
    """Return all registered model classes by name."""
    return {name: model.model_cls for name, model in get_all_model_specs().items()}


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
                except _ModelRegistrationError:
                    raise
                except Exception as e:
                    logger.warning_rank0("Failed to load model %r: %s", module_name, e)


__all__ = [
    "TurboModelSpec",
    "get_all_model_specs",
    "get_all_models",
    "get_model",
    "get_model_spec",
    "iter_model_module_paths",
    "register_model",
    "validate_model_class",
]
