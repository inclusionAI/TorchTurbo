"""Model plugin contract and registration hook."""

from __future__ import annotations

import inspect

from ..plugins import Plugin, PluginManager
from .registry import TurboModelSpec, _register_models


class ModelPlugin(Plugin):
    """Contribute model classes and metadata through the model registry."""

    def get_model_specs(self) -> list[TurboModelSpec]:
        """Return model classes and metadata for registration."""
        raise NotImplementedError


def _register_model_plugin(plugin: ModelPlugin) -> None:
    """Register the models declared by one plugin as a batch."""
    origin = f"plugin {plugin.plugin_name!r} ({inspect.getfile(type(plugin))})"
    specs = plugin.get_model_specs()
    if not isinstance(specs, list) or not all(isinstance(spec, TurboModelSpec) for spec in specs):
        raise TypeError(f"{origin} must return a list of TurboModelSpec objects.")
    if not specs:
        raise ValueError(f"{origin} returned no TurboModelSpec.")

    _register_models(specs, origin=origin)


PluginManager.register_load_hook(ModelPlugin, _register_model_plugin)

__all__ = ["ModelPlugin"]
