"""TorchTurbo distributed training engine.

Importing torchturbo discovers built-in adapters, backends, and models.
Call :func:`activate` to enable a framework adapter and load configured plugins.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from .logging import get_logger
from .detector import FrameworkDetector
from .engine import (
    BaseBackend,
    EngineConfig,
    FSDP2Backend,
    FSDPConfig,
    FreezePolicy,
    LossChunkConfig,
    MoEConfig,
    MTPConfig,
    MixedPrecisionPolicy,
    OpsConfig,
    ParameterGroup,
    TorchTurboEngine,
    get_available_backends,
    register_backend,
)
from .registry import (
    BaseAdapter,
    BasePatch,
    get_adapter,
    register_adapter,
)
from .utils.transformers_utils import patch_dynamic_module_loading

if TYPE_CHECKING:
    from .engine import TorchTurboArgs


__version__ = "0.1.0"
__all__ = [
    "BaseAdapter",
    "BasePatch",
    "BaseBackend",
    "EngineConfig",
    "FSDP2Backend",
    "FrameworkDetector",
    "FSDPConfig",
    "FreezePolicy",
    "LossChunkConfig",
    "MoEConfig",
    "MTPConfig",
    "MixedPrecisionPolicy",
    "OpsConfig",
    "ParameterGroup",
    "TorchTurboEngine",
    "activate",
    "detect",
    "detect_all",
    "get_available_backends",
    "get_logger",
    "register_adapter",
    "register_backend",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Auto-discovery and activation
# ---------------------------------------------------------------------------


def _discover_builtin_adapters() -> None:
    """Import built-in adapter packages so they auto-register.

    Only the immediate children of :mod:`torchturbo.adapters` are imported —
    each adapter registers itself via ``@register_adapter`` in its package
    ``__init__``. Framework-coupled submodules (e.g. the swift-base subclasses
    in ``msswift.pipeline`` / ``loader`` / ``args``, which must live at module
    top level for dill pickling) are imported lazily by the adapter's
    ``activate()``. This keeps the swift and llamafactory adapters isolated:
    ``import torchturbo`` (and this discovery sweep) never drags in a framework
    that isn't being used, so running one framework emits no import warnings
    about — and requires — neither the other framework nor its adapter modules.

    Depth-1 ``iter_modules`` is used instead of recursive ``walk_packages`` so
    those framework-coupled submodules are not eagerly imported here.
    """
    import importlib
    import pkgutil

    from . import adapters as adapters_pkg

    for _importer, module_name, _is_pkg in pkgutil.iter_modules(
        adapters_pkg.__path__,
        prefix=adapters_pkg.__name__ + ".",
    ):
        try:
            importlib.import_module(module_name)
        except Exception:
            logger.warning_rank0("Failed to import adapter %s", module_name, exc_info=True)


def detect() -> str | None:
    """Detect which training framework is active."""
    return FrameworkDetector.detect()


def detect_all() -> list[str]:
    """Detect all active training frameworks."""
    return FrameworkDetector.detect_all()


def activate(
    name: str | None = None, *, tt_args: TorchTurboArgs | None = None
) -> BaseAdapter | None:
    """Activate one adapter and load configured plugins.

    Args:
        name: Adapter name. If omitted, activate only when detection finds
            exactly one framework and auto-activation is enabled.
        tt_args: Optional parsed launcher arguments to store for framework
            callbacks. When omitted, previously stored args (via
            :func:`set_torchturbo_args`) are still used for plugin loading.

    Returns:
        The selected adapter, or None if auto-activation was skipped.

    Raises:
        ValueError: If the requested adapter is unknown.
    """
    from .engine.args import get_torchturbo_args, set_torchturbo_args
    from .engine.plugins import get_plugin_manager

    if name is not None:
        adapter = get_adapter(name)
        if adapter is None:
            raise ValueError(f"No adapter registered for {name!r}")
    else:
        if os.environ.get("TORCH_TURBO_DISABLE", "").lower() in ("1", "true", "yes"):
            logger.info_rank0("torchturbo disabled via TORCH_TURBO_DISABLE env var.")
            return None

        detected = FrameworkDetector.detect_all()
        if not detected:
            return None
        if len(detected) > 1:
            logger.info_rank0(
                "Multiple frameworks detected (%s); skipping auto-activation. "
                "Activate the intended adapter explicitly.",
                ", ".join(detected),
            )
            return None
        name = detected[0]
        adapter = get_adapter(name)
        if adapter is None:
            return None

    args = tt_args if tt_args is not None else get_torchturbo_args()
    if args is not None and args.plugins:
        get_plugin_manager().load(args.plugins)
    if tt_args is not None:
        set_torchturbo_args(tt_args)

    if adapter.is_active:
        return adapter

    logger.info_rank0("Activating adapter for %r", name)
    patch_dynamic_module_loading()
    adapter.activate()
    return adapter


# Discovery at import time, activation is explicit (see ``activate``).
_discover_builtin_adapters()

# Register built-in models and model plugin load hook
from . import models as _models_pkg  # noqa: F401
