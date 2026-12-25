"""LlamaFactory v0 adapter for TorchTurbo.

Activation registers model templates, collects patches, and intercepts
``run_exp``. Active adapters also receive newly registered models via
:meth:`on_models_registered`.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ...engine import TorchTurboEngine
from ...logging import get_logger
from ...registry import BaseAdapter, register_adapter
from .compat import is_llamafactory_v0
from .patches import (
    AcceleratorPatch,
    CreateRefModelPatch,
    DictFieldPatch,
    LoadModelPatch,
    LogCallbackPatch,
    PackedInputCollatorPatch,
    PretrainProcessorPatch,
    RegisterAutoclassPatch,
    RunExpPatch,
    TrainerClassPatch,
)
from .utils import build_config_from_lf_args, build_lora_config_from_lf_args, compute_sft_loss

if TYPE_CHECKING:
    from ...models.registry import TurboModelSpec


logger = get_logger(__name__)

__all__ = [
    "LlamaFactoryV0Adapter",
    "build_config_from_lf_args",
    "build_lora_config_from_lf_args",
    "compute_sft_loss",
]


@register_adapter("llamafactory_v0", priority=10)
class LlamaFactoryV0Adapter(BaseAdapter):
    """Install the TorchTurbo hooks for LlamaFactory v0.

    Patches are registered as ``BasePatch`` subclasses and managed
    by the ``BaseAdapter`` lifecycle.
    """

    def __init__(self) -> None:
        super().__init__()
        self.engine: TorchTurboEngine | None = None
        self.stage: str | None = None
        self.peft_config: Any | None = None

    def get_framework_version(self) -> str:
        """Return the LlamaFactory version string."""
        from .compat import get_llamafactory_version

        return get_llamafactory_version()

    def detect(self) -> bool:
        """Detect if LlamaFactory v0 is active in this process."""
        lf_loaded = any(
            key.startswith("llamafactory") and not key.startswith("llamafactory.v1")
            for key in sys.modules
        )
        if not lf_loaded:
            import importlib.util

            if importlib.util.find_spec("llamafactory") is None:
                return False
        return is_llamafactory_v0()

    def activate(self) -> None:
        """Register patches (engine is built later inside RunExpPatch)."""
        if self._active:
            return

        # Register LF templates and patches for currently registered models.
        self._register_lf_templates()

        # Register patches — inner patches applied by RunExpPatch
        self.add_patch(PackedInputCollatorPatch())
        self.add_patch(LoadModelPatch(adapter=self))
        self.add_patch(CreateRefModelPatch(adapter=self))
        self.add_patch(AcceleratorPatch())
        self.add_patch(TrainerClassPatch(adapter=self))
        self.add_patch(RegisterAutoclassPatch())
        self.add_patch(PretrainProcessorPatch())
        self.add_patch(LogCallbackPatch())

        # Fix HfArgumentParser: dict-typed CLI args like --lr_scheduler_kwargs
        # fail because argparse calls dict(cli_string).  Patch in __init__,
        # before get_train_args is ever called.
        self.add_patch(DictFieldPatch())

        # RunExpPatch is special: it intercepts run_exp, builds the
        # engine, then calls self.apply_patches(engine) for the rest
        run_exp_patch = RunExpPatch(adapter=self)
        run_exp_patch.patch()  # apply immediately (no engine needed yet)

        self._active = True
        logger.info_rank0("LlamaFactory v0 adapter activated (patches registered)")

    def deactivate(self) -> None:
        """Revert all patches."""
        if not self._active:
            return

        self.revert_patches()

        self.engine = None
        self._active = False
        logger.info_rank0("LlamaFactory v0 adapter deactivated.")

    def on_models_registered(self, specs: Sequence[TurboModelSpec]) -> None:
        """Register LF templates and patches for newly registered models."""
        self._register_lf_templates(specs)

    def _register_lf_templates(
        self, specs: Sequence[TurboModelSpec] | None = None
    ) -> None:
        """Register LF templates and patches for the given models (or all registered models).

        Looks for ``lf_template.py`` in each model's ``template_package`` and
        invokes optional ``get_patches()`` and ``register()`` hooks.
        """
        import importlib.util

        from ...models.registry import iter_model_module_paths

        for model_name, module_path in iter_model_module_paths("lf_template", specs):
            if importlib.util.find_spec(module_path) is None:
                continue
            mod = importlib.import_module(module_path)
            get_patches = vars(mod).get("get_patches")
            if get_patches is not None:
                for patch in get_patches():
                    self.add_patch(patch)
            register = vars(mod).get("register")
            if register is not None:
                register()
                logger.debug("Registered LF template for model %r", model_name)
