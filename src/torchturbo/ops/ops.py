from __future__ import annotations

from collections.abc import Mapping

from torchturbo.runtime import DeviceRuntime

from .base import OpPolicy
from .dispatcher import OpDispatcher
from .plugins import OpPluginSpec
from .registry import registry

_OPS: OpDispatcher | None = None
_OPS_PLUGIN_SPECS: list[OpPluginSpec] = []


def get_or_create_ops(
    *,
    device_runtime: DeviceRuntime,
    default_policy: OpPolicy = OpPolicy.AUTO,
    overrides: Mapping[str, str] | None = None,
    plugin_specs: list[OpPluginSpec] | None = None,
) -> OpDispatcher:
    """Return or create the process-wide dispatcher.

    Reuse requires matching device, policy, overrides, and collected bindings.
    """
    global _OPS, _OPS_PLUGIN_SPECS

    if not isinstance(default_policy, OpPolicy):
        raise TypeError("default_policy must be an OpPolicy.")
    requested_overrides = dict(overrides or {})
    requested_plugins = plugin_specs if plugin_specs is not None else []

    if _OPS is None:
        _OPS = OpDispatcher(
            device_runtime=device_runtime,
            registry=registry,
            plugin_specs=requested_plugins,
            default_policy=default_policy,
            overrides=requested_overrides,
        )
        _OPS_PLUGIN_SPECS = requested_plugins.copy()
        return _OPS

    conflicts: list[str] = []
    if _OPS_PLUGIN_SPECS != requested_plugins:
        conflicts.append(f"plugin_specs={_OPS_PLUGIN_SPECS!r} vs {requested_plugins!r}")
    if _OPS.device_runtime.turbo_device != device_runtime.turbo_device:
        conflicts.append(
            f"device={_OPS.device_runtime.turbo_device.value!r} vs "
            f"{device_runtime.turbo_device.value!r}"
        )
    if _OPS.default_policy != default_policy:
        conflicts.append(
            f"policy={_OPS.default_policy.value!r} vs {default_policy.value!r}"
        )
    if _OPS.overrides != requested_overrides:
        conflicts.append(
            f"overrides={_OPS.overrides!r} vs {requested_overrides!r}"
        )
    if conflicts:
        raise RuntimeError(
            "Ops dispatcher is already configured for this process with an "
            "incompatible configuration (" + ", ".join(conflicts) + ")."
        )

    return _OPS


def get_ops() -> OpDispatcher:
    if _OPS is None:
        raise RuntimeError(
            "Ops dispatcher is not configured. Initialize TorchTurboEngine or "
            "call get_or_create_ops()."
        )
    return _OPS


def get_ops_or_none() -> OpDispatcher | None:
    """Return the active dispatcher, if an engine has configured it."""
    return _OPS


class _OpsProxy:
    def __getattr__(self, name: str):
        return getattr(get_ops(), name)

    def __repr__(self) -> str:
        return "<ops proxy>"


ops = _OpsProxy()


__all__ = ["get_ops", "get_ops_or_none", "get_or_create_ops", "ops"]
