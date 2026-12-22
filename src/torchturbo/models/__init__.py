"""torchturbo models — each model in its own directory.
"""

from ..engine.config import ParameterGroup
from .base import TurboModel, TurboVLMModel
from .plugins import ImportRef, TurboModelSpec
from .registry import (
    RegisteredModel,
    _register_builtins,
    get_all_model_specs,
    get_all_models,
    get_model,
    get_model_spec,
    register_model,
)

# Auto-register built-in models
_register_builtins()

__all__ = [
    "ParameterGroup",
    "ImportRef",
    "RegisteredModel",
    "TurboModel",
    "TurboModelSpec",
    "TurboVLMModel",
    "get_all_model_specs",
    "get_all_models",
    "get_model",
    "get_model_spec",
    "register_model",
]
