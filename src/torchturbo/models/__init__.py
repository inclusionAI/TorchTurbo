"""torchturbo models — each model in its own directory.
"""

from ..engine.config import ParameterGroup
from .base import TurboModel, TurboVLMModel
from .registry import (
    ImportRef,
    ModelPluginConsumer,
    ModelSpec,
    TurboModelSpec,
    _register_builtins,
    clear_model_registry,
    get_all_model_specs,
    get_all_models,
    get_model,
    get_model_spec,
    register_model,
    register_model_spec,
    resolve_model,
)

# Auto-register built-in models
_register_builtins()

__all__ = [
    "ParameterGroup",
    "ImportRef",
    "ModelPluginConsumer",
    "ModelSpec",
    "TurboModel",
    "TurboModelSpec",
    "TurboVLMModel",
    "clear_model_registry",
    "get_all_model_specs",
    "get_all_models",
    "get_model",
    "get_model_spec",
    "register_model",
    "register_model_spec",
    "resolve_model",
]
