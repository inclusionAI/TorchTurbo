"""Shared, opt-in test fixtures."""

import importlib

import pytest


@pytest.fixture
def native_cpu_ops(monkeypatch):
    """Restore runtime and operator configuration after each test."""
    from torchturbo.ops import OpPolicy, get_or_create_ops
    from torchturbo.runtime import runtime as runtime_module
    from torchturbo.runtime.cpu import CpuRuntime

    runtime = CpuRuntime()
    monkeypatch.setattr(runtime_module, "_SELECTED_RUNTIME", runtime)
    ops = importlib.import_module("torchturbo.ops.ops")
    monkeypatch.setattr(ops, "_OPS", None)
    monkeypatch.setattr(ops, "_OPS_PLUGIN_SPECS", [])
    get_or_create_ops(device_runtime=runtime, default_policy=OpPolicy.NATIVE)
