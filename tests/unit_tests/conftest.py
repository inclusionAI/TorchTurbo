"""Isolation for tests that exercise process-wide plugin registration."""

import sys

import pytest


@pytest.fixture
def isolated_plugin_manager(monkeypatch):
    from torchturbo.engine.plugins import PluginManager

    monkeypatch.setattr(PluginManager, "_instance", None)
    monkeypatch.setattr(PluginManager, "_load_hooks", list(PluginManager._load_hooks))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name == "example_vlm" or name.startswith(("torchturbo_plugin.", "example_vlm.")):
            sys.modules.pop(name)


@pytest.fixture
def isolated_model_registry(monkeypatch):
    from torchturbo.models import registry

    monkeypatch.setattr(registry, "_MODELS", registry._MODELS.copy())
