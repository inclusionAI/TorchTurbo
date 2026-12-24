"""torchturbo models — each model in its own directory.
"""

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

# Auto-register built-in models
_register_builtins()

__all__ = [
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
