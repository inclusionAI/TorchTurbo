"""Shared registry for resolved built-in and plugin model classes."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from pkgutil import iter_modules
from typing import TYPE_CHECKING

from ..logging import get_logger
from .base import TurboModel, TurboVLMModel

if TYPE_CHECKING:
    from transformers import PretrainedConfig


logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RegisteredModel:
    """Runtime metadata shared by the engine and framework adapters."""

    name: str
    model_type: str
    model_cls: type[TurboModel]
    config_cls: type[PretrainedConfig]
    auto_class: type
    template_package: str | None
    origin: str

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


# Both lookup keys point to the same record. Enumerate by canonical name only.
_MODELS: dict[str, RegisteredModel] = {}


def _check_model_keys(keys: Iterable[tuple[str, str]], origin: str) -> None:
    pending: dict[str, str] = {}
    for name, model_type in keys:
        if not name or not model_type:
            raise ValueError("Model name and model_type must be non-empty.")
        for key in dict.fromkeys((name, model_type)):
            existing = _MODELS.get(key)
            if existing is not None:
                raise _ModelRegistrationError(
                    f"Duplicate model registration {name!r}: {key!r} already belongs to "
                    f"{existing.name!r} from {existing.origin}, new origin={origin}."
                )
            if key in pending:
                raise _ModelRegistrationError(
                    f"Duplicate model registration {name!r}: {key!r} already belongs to "
                    f"{pending[key]!r} in {origin}."
                )
            pending[key] = name


def validate_model_class(model_cls: type, model_type: str | None) -> None:
    """Check the shared contract for registered and explicitly supplied classes."""
    from transformers import PreTrainedModel

    if not isinstance(model_cls, type) or not issubclass(model_cls, TurboModel):
        raise TypeError(
            f"TorchTurboEngine requires a TurboModel subclass. Got {model_cls!r} "
            f"for model_type={model_type!r}."
        )
    if not issubclass(model_cls, PreTrainedModel):
        raise TypeError(
            f"{model_cls.__name__} must also inherit transformers.PreTrainedModel."
        )


def _register_models(models: list[RegisteredModel], *, exist_ok: bool = True) -> None:
    """Publish a resolved batch. HF registration errors must abort startup."""
    from transformers import AutoConfig, PretrainedConfig

    # Importing a plugin's classes can itself run registration decorators.
    keys = [(model.name, model.model_type) for model in models]
    origin = models[0].origin
    _check_model_keys(keys, origin)
    for model in models:
        validate_model_class(model.model_cls, model.model_type)
        config = model.config_cls
        if not isinstance(config, type) or not issubclass(config, PretrainedConfig):
            raise TypeError(f"Model {model.name!r} must use a PretrainedConfig subclass.")
        if config.model_type != model.model_type:
            raise ValueError(
                f"Model {model.name!r} declares model_type={model.model_type!r}, "
                f"but {config.__name__}.model_type is {config.model_type!r}."
            )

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
        _MODELS[model.name] = _MODELS[model.model_type] = model
        logger.debug("Registered model %r from %s", model.name, model.origin)


def register_model(
    name: str,
    config_cls: type[PretrainedConfig],
    auto_class: type | None = None,
    exist_ok: bool = True,
) -> Callable[[type[TurboModel]], type[TurboModel]]:
    """Register a built-in class directly while its decorator is running."""
    if auto_class is None:
        from transformers import AutoModelForCausalLM

        auto_class = AutoModelForCausalLM

    def decorator(model_cls: type[TurboModel]) -> type[TurboModel]:
        model = RegisteredModel(
            name=name,
            model_type=name,
            model_cls=model_cls,
            config_cls=config_cls,
            auto_class=auto_class,
            template_package=sys.modules[model_cls.__module__].__package__,
            origin=f"builtin {model_cls.__module__}.{model_cls.__qualname__}",
        )
        _register_models([model], exist_ok=exist_ok)
        return model_cls

    return decorator


def get_model_spec(name_or_type: str) -> RegisteredModel | None:
    """Look up resolved metadata by name or config model type."""
    return _MODELS.get(name_or_type)


def get_all_model_specs() -> dict[str, RegisteredModel]:
    """Return each registered model once, keyed by name."""
    return {key: model for key, model in _MODELS.items() if key == model.name}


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
    "RegisteredModel",
    "get_all_model_specs",
    "get_all_models",
    "get_model",
    "get_model_spec",
    "iter_model_module_paths",
    "register_model",
]
