"""TorchTurbo model abstractions and shared model registry."""

from ..engine.config import ParameterGroup
from .base import TurboModel, TurboVLMModel
from .registry import (
    TurboModelSpec,
    _register_builtins,
    get_all_model_specs,
    get_all_models,
    get_model,
    get_model_spec,
    register_model,
)

# Auto-register built-in models and bind the ModelPlugin load hook.
_register_builtins()
from .plugins import ModelPlugin

__all__ = [
    "ModelPlugin",
    "ParameterGroup",
    "TurboModel",
    "TurboModelSpec",
    "TurboVLMModel",
    "get_all_model_specs",
    "get_all_models",
    "get_model",
    "get_model_spec",
    "register_model",
]
