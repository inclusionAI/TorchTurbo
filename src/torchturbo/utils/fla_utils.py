"""Compatibility helpers for importing FLA operations across module layouts."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, Literal, overload

__all__ = [
    "import_fla_causal_conv1d",
    "import_fla_rms_norm_gated",
]

_CAUSAL_CONV1D_MODULES = (
    "fla.modules.convolution",
    "fla.modules.causal_conv1d",
)

_RMS_NORM_GATED_MODULES = (
    "fla.modules.fused_norm_gate",
    "fla.modules.norm.fused_norm_gate",
)


def _module_prefixes(module_path: str) -> set[str]:
    """Return all dotted prefixes of a module path, including the path itself."""
    parts = module_path.split(".")
    return {".".join(parts[:i]) for i in range(1, len(parts) + 1)}


def _is_missing_module(exc: ModuleNotFoundError, module_path: str) -> bool:
    """Check whether the requested module or one of its parents is missing."""
    return exc.name in _module_prefixes(module_path)


def _import_fla_symbol(
    symbol_name: str,
    module_paths: tuple[str, ...],
    *,
    optional: bool,
) -> Callable[..., Any] | None:
    """Import a callable from the first compatible FLA module.

    Args:
        symbol_name: Name of the callable to resolve.
        module_paths: Candidate module paths in descending priority order.
        optional: Whether to return None when all candidates are missing.

    Returns:
        The first matching callable, or None if optional and unavailable.

    Raises:
        ImportError: If a candidate has an internal import failure or no
            candidate provides the required symbol.
    """
    missing: list[str] = []

    for module_path in module_paths:
        try:
            module = importlib.import_module(module_path)
        except ModuleNotFoundError as exc:
            if not _is_missing_module(exc, module_path):
                raise
            missing.append(f"{module_path} (missing module {exc.name!r})")
            continue

        namespace = vars(module)
        if symbol_name in namespace:
            return namespace[symbol_name]

        missing.append(f"{module_path} (missing symbol {symbol_name!r})")

    if optional:
        return None

    raise ImportError(
        f"Cannot import {symbol_name!r} from fla-core. "
        f"Checked {', '.join(missing)}. "
        "Install a compatible version of fla-core."
    )


@overload
def import_fla_causal_conv1d(
    *, optional: Literal[False] = False
) -> Callable[..., Any]: ...


@overload
def import_fla_causal_conv1d(
    *, optional: Literal[True]
) -> Callable[..., Any] | None: ...


@overload
def import_fla_causal_conv1d(
    *, optional: bool
) -> Callable[..., Any] | None: ...


def import_fla_causal_conv1d(
    *, optional: bool = False
) -> Callable[..., Any] | None:
    """Import the FLA causal convolution operation.

    The legacy convolution module takes precedence when both layouts exist.

    Args:
        optional: Whether to return None when neither layout provides the
            operation.

    Returns:
        The causal convolution callable, or None if optional and unavailable.

    Raises:
        ImportError: If an internal import fails or the required operation
            is unavailable.
    """
    return _import_fla_symbol(
        "causal_conv1d",
        _CAUSAL_CONV1D_MODULES,
        optional=optional,
    )


@overload
def import_fla_rms_norm_gated(
    *, optional: Literal[False] = False
) -> Callable[..., Any]: ...


@overload
def import_fla_rms_norm_gated(
    *, optional: Literal[True]
) -> Callable[..., Any] | None: ...


@overload
def import_fla_rms_norm_gated(
    *, optional: bool
) -> Callable[..., Any] | None: ...


def import_fla_rms_norm_gated(
    *, optional: bool = False
) -> Callable[..., Any] | None:
    """Import the FLA gated RMS normalization operation.

    The legacy fused_norm_gate module takes precedence when both layouts exist.

    Args:
        optional: Whether to return None when neither layout provides the
            operation.

    Returns:
        The gated RMS normalization callable, or None if optional and
        unavailable.

    Raises:
        ImportError: If an internal import fails or the required operation
            is unavailable.
    """
    return _import_fla_symbol(
        "rms_norm_gated",
        _RMS_NORM_GATED_MODULES,
        optional=optional,
    )
