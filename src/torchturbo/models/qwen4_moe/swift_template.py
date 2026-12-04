"""Register Qwen4 MoE for Swift's Qwen-style text SFT inputs."""

from __future__ import annotations

from ...logging import get_logger
from ..qwen3_5.swift_template import register as register_qwen3_5_template

logger = get_logger(__name__)

NATIVE_MODEL_TYPE = "qwen3_5_moe"
TEMPLATE_TYPE = "qwen3_5"


def register() -> None:
    """Use Swift's Qwen text template with the Qwen4 processor."""
    register_qwen3_5_template()

    from swift.model.model_meta import MODEL_MAPPING

    from ...adapters.msswift.loader import get_turbo_model_loader
    from .swift_loader import Qwen4MoeLoader

    native_meta = MODEL_MAPPING.get(NATIVE_MODEL_TYPE)
    turbo_meta = MODEL_MAPPING.get("turbo_qwen4_moe")
    if native_meta is None or turbo_meta is None:
        logger.warning_rank0(
            "qwen4_moe needs Swift's %s loader and its Turbo model registration",
            NATIVE_MODEL_TYPE,
        )
        return

    turbo_meta.template = TEMPLATE_TYPE
    turbo_meta.model_groups[0].template = TEMPLATE_TYPE
    turbo_meta.candidate_templates = [TEMPLATE_TYPE]
    turbo_meta.loader = get_turbo_model_loader(Qwen4MoeLoader)
    turbo_meta.requires = [*native_meta.requires, "tiktoken"]
    turbo_meta.tags = list(native_meta.tags)


__all__ = ["NATIVE_MODEL_TYPE", "TEMPLATE_TYPE", "register"]
