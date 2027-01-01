"""Resolve Ling checkpoints before LlamaFactory sets up the model."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING

from ...registry import BasePatch
from .configuration_ling3_3_flash import resolve_ling_config

if TYPE_CHECKING:
    from llamafactory.hparams import ModelArguments
    from transformers import PretrainedConfig

    from ...engine import TorchTurboEngine


class Ling33FlashConfigPatch(BasePatch):
    name = "ling3_3_flash_config"
    supported_versions = "==0.9.5"

    def __init__(self) -> None:
        self._original = None

    def patch(self, engine: TorchTurboEngine) -> None:
        from llamafactory import model

        if self._original is not None:
            return
        original = model.loader.load_config
        self._original = original

        @wraps(original)
        def load_config(model_args: ModelArguments) -> PretrainedConfig:
            return resolve_ling_config(original(model_args))

        # LF's training loader and the reference model use different aliases.
        model.loader.load_config = model.load_config = load_config

    def revert(self) -> None:
        if self._original is not None:
            from llamafactory import model

            model.loader.load_config = model.load_config = self._original
            self._original = None


def get_patches() -> list[BasePatch]:
    return [Ling33FlashConfigPatch()]
