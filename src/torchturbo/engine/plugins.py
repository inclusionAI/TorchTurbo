"""Compatibility shim re-exporting legacy plugin symbols.

Core plugin primitives live in :mod:`torchturbo.plugins`. Domain plugin
contracts live in their owning packages: :mod:`torchturbo.dataset.plugins`,
:mod:`torchturbo.engine.checkpoint.plugins`, :mod:`torchturbo.models.plugins`,
and :mod:`torchturbo.ops.plugins`. New code should import from those modules
directly rather than adding exports here.
"""

from __future__ import annotations

from typing import Any

from ..dataset.plugins import DatasetPlugin, DatasetPrepareContext
from ..plugins import Plugin, PluginManager, register_plugin
from .checkpoint.plugins import CheckpointExportPlugin


# Resolve OpPlugin lazily so importing this shim does not pull in torch/ops.
def __getattr__(name: str) -> Any:
    if name == "OpPlugin":
        from ..ops.plugins import OpPlugin

        globals()[name] = OpPlugin
        return OpPlugin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Plugin",
    "PluginManager",
    "CheckpointExportPlugin",
    "DatasetPlugin",
    "DatasetPrepareContext",
    "OpPlugin",
    "register_plugin",
]
