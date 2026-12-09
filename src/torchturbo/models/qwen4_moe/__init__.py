"""Qwen4 MoE (e.g. Qwen4-35B-A3B) model support."""

from .configuration_qwen4_moe import (
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)
from .model import TurboQwen4MoeForConditionalGeneration

__all__ = [
    "Qwen4MoeConfig",
    "Qwen4MoeTextConfig",
    "Qwen4MoeVisionConfig",
    "TurboQwen4MoeForConditionalGeneration",
]
