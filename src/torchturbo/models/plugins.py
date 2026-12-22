"""Model declarations contributed by --tt_plugin files."""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from typing import Any

from ..engine.plugins import ModelPlugin, Plugin, PluginConsumer, PluginManager
from .registry import RegisteredModel, _check_model_keys, _register_models


@dataclass(frozen=True, slots=True)
class ImportRef:
    """A module and attribute path resolved during plugin registration."""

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


_DEFAULT_AUTO_CLASS = ImportRef("transformers", "AutoModelForCausalLM")


@dataclass(frozen=True, slots=True)
class TurboModelSpec:
    """Model references resolved during activation, before the adapter starts."""

    name: str
    model_type: str
    model_cls: ImportRef
    config_cls: ImportRef
    auto_class: ImportRef = _DEFAULT_AUTO_CLASS
    template_package: str | None = None

    def __post_init__(self) -> None:
        for name, ref in (
            ("model_cls", self.model_cls),
            ("config_cls", self.config_cls),
            ("auto_class", self.auto_class),
        ):
            if not isinstance(ref, ImportRef):
                raise TypeError(f"TurboModelSpec.{name} must be an ImportRef.")

    def _resolve(self, origin: str) -> RegisteredModel:
        return RegisteredModel(
            name=self.name,
            model_type=self.model_type,
            model_cls=self.model_cls.load(),
            config_cls=self.config_cls.load(),
            auto_class=self.auto_class.load(),
            template_package=self.template_package,
            origin=origin,
        )


class ModelPluginConsumer(PluginConsumer):
    """Resolve one plugin's declarations before publishing any of its models."""

    def matches(self, plugin: Plugin) -> bool:
        return isinstance(plugin, ModelPlugin)

    def consume(self, plugin: Plugin) -> None:
        if not isinstance(plugin, ModelPlugin):
            raise TypeError("Expected a ModelPlugin.")
        origin = f"plugin {plugin.plugin_name!r} ({inspect.getfile(type(plugin))})"
        specs = plugin.get_model_specs()
        if not specs:
            raise ValueError(f"{origin} returned no TurboModelSpec.")
        if not isinstance(specs, list) or not all(isinstance(spec, TurboModelSpec) for spec in specs):
            raise TypeError(f"{origin} must return a list of TurboModelSpec objects.")

        # Reject known conflicts before importing any model implementations.
        keys = [(spec.name, spec.model_type) for spec in specs]
        _check_model_keys(keys, origin)
        _register_models([spec._resolve(origin) for spec in specs])


def load_model_plugins(entries: list[str]) -> None:
    """Register plugin model specs before framework activation."""
    if entries:
        manager = PluginManager.get_or_create(entries)
        manager.try_consume(ModelPluginConsumer(), strict=True)
