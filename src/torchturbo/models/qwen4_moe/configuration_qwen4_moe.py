"""Configuration classes for Qwen4 MoE checkpoints (``model_type="qwen4_moe"``)."""

from __future__ import annotations

from typing import Any, ClassVar

from huggingface_hub.dataclasses import strict

from ..qwen4_exp.configuration_qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)


@strict
class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    """Text backbone configuration for ``qwen4_moe`` checkpoints."""

    model_type = "qwen4_moe_text"

    hc_lowrank: int = 256
    num_experts: int = 256
    num_experts_per_tok: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    output_gate_type: str | None = "sigmoid"
    mtp_num_hidden_layers: int = 0
    mtp: dict[str, Any] | None = None


@strict
class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
    """Vision encoder configuration for ``qwen4_moe`` checkpoints."""

    model_type = "qwen4_moe_vision"

    out_hidden_size: int = 2048


@strict
class Qwen4MoeConfig(Qwen4ExpConfig):
    """Composite multimodal configuration for ``qwen4_moe`` checkpoints."""

    model_type = "qwen4_moe"
    sub_configs: ClassVar[dict[str, type]] = {
        "vision_config": Qwen4MoeVisionConfig,
        "text_config": Qwen4MoeTextConfig,
    }

    def __post_init__(self, **kwargs):
        if (
            isinstance(self.vision_config, dict)
            and self.vision_config.get("model_type") == "qwen4_moe"
        ):
            self.vision_config["model_type"] = "qwen4_moe_vision"
        super().__post_init__(**kwargs)


__all__ = ["Qwen4MoeConfig", "Qwen4MoeTextConfig", "Qwen4MoeVisionConfig"]
