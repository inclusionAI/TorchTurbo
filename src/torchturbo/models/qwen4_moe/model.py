"""TorchTurbo model registration for Qwen4 MoE (``model_type="qwen4_moe"``)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from transformers import AutoModelForImageTextToText

from ...engine.config import EngineConfig
from ..qwen4_exp.model import TurboQwen4ExpForConditionalGeneration
from ..qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel, Qwen4ExpVisionModel
from ..registry import register_model
from .configuration_qwen4_moe import (
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)


class Qwen4MoeTextModel(Qwen4ExpTextModel):
    """Text backbone registered against :class:`Qwen4MoeTextConfig`."""

    config_class = Qwen4MoeTextConfig


class Qwen4MoeVisionModel(Qwen4ExpVisionModel):
    """Vision encoder registered against :class:`Qwen4MoeVisionConfig`."""

    config_class = Qwen4MoeVisionConfig


@register_model(
    "qwen4_moe",
    config_cls=Qwen4MoeConfig,
    auto_class=AutoModelForImageTextToText,
)
class TurboQwen4MoeForConditionalGeneration(TurboQwen4ExpForConditionalGeneration):
    """Qwen4 MoE VLM (e.g. Qwen4-35B-A3B) integrated with TorchTurbo."""

    config_class = Qwen4MoeConfig
    _text_model_cls = Qwen4MoeTextModel
    _vision_model_cls = Qwen4MoeVisionModel

    @classmethod
    @contextmanager
    def init_context(
        cls, config: Qwen4MoeConfig, engine_config: EngineConfig
    ) -> Iterator[None]:
        if engine_config.mtp.enabled:
            raise ValueError("Qwen4 MoE MTP training is not supported.")

        config.text_config.mtp_num_hidden_layers = 0
        mtp = config.text_config.mtp
        if mtp is not None and "num_hidden_layers" in mtp:
            config.text_config.mtp = {**mtp, "num_hidden_layers": 0}
        with super().init_context(config, engine_config):
            yield


__all__ = [
    "Qwen4MoeTextModel",
    "Qwen4MoeVisionModel",
    "TurboQwen4MoeForConditionalGeneration",
]
