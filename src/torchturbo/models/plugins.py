"""Model declarations contributed by --tt_plugin files."""

from __future__ import annotations

import inspect

from ..engine.plugins import ModelPlugin, Plugin, PluginConsumer, PluginManager
from .registry import TurboModelSpec, _register_models


class ModelPluginConsumer(PluginConsumer):
    """Register the models declared by one plugin as a batch."""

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

        _register_models(specs, origin=origin)


def load_model_plugins(entries: list[str]) -> None:
    """Register plugin model specs before framework activation."""
    if entries:
        manager = PluginManager.get_or_create(entries)
        manager.try_consume(ModelPluginConsumer(), strict=True)
