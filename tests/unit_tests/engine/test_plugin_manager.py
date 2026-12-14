"""Tests for the process-wide PluginManager."""

from __future__ import annotations

import sys
import textwrap

import pytest

from torchturbo.engine.plugins import ModelPlugin, Plugin, PluginConsumer, PluginManager
from torchturbo.models import ImportRef, TurboModelSpec
from torchturbo.models import registry as model_registry
from torchturbo.models.registry import ModelPluginConsumer, get_model_spec


@pytest.fixture(autouse=True)
def _clear_manager_and_test_model_specs():
    PluginManager.clear()
    before = set(model_registry._MODELS)
    yield
    # PluginManager no longer owns consumers, so test callers must undo their own
    # model registrations.  Drop any spec this test leaked.
    for name in list(model_registry._MODELS):
        if name in before:
            continue
        entry = model_registry._MODELS[name]
        model_registry.unregister_model_spec(entry.spec, entry.origin)
    PluginManager.clear()
    for name in list(sys.modules):
        if name.startswith("torchturbo_plugin."):
            del sys.modules[name]


def _write_model_plugin(path, name: str) -> str:
    path.write_text(
        textwrap.dedent(
            f"""
            from torchturbo.engine.plugins import ModelPlugin, register_plugin
            from torchturbo.models import ImportRef, TurboModelSpec


            @register_plugin({name!r})
            class TestModelPlugin(ModelPlugin):
                def get_model_specs(self):
                    return [
                        TurboModelSpec(
                            name={name!r},
                            model_type={name!r},
                            model_cls=ImportRef("missing_test_module", "Model"),
                        )
                    ]
            """
        )
    )
    return str(path)


def test_model_consumer_registers_lazy_metadata_without_importing_model(tmp_path):
    path = _write_model_plugin(tmp_path / "plugin.py", "lazy_model")
    manager = PluginManager.get_or_create([path])
    assert isinstance(manager.plugins[0], ModelPlugin)

    manager.consume(ModelPluginConsumer(), strict=True)

    spec = get_model_spec("lazy_model")
    assert spec is not None
    assert spec.model_cls.module == "missing_test_module"
    assert "missing_test_module" not in sys.modules


def test_manager_rejects_incompatible_binding_after_consumption(tmp_path):
    path = _write_model_plugin(tmp_path / "plugin.py", "first_model")
    manager = PluginManager.get_or_create([path])
    manager.consume(ModelPluginConsumer(), strict=True)

    with pytest.raises(ValueError, match="already configured"):
        PluginManager.get_or_create([])
    assert PluginManager.get_or_create([path]) is manager


def test_model_consumer_rollback_removes_only_its_own_metadata(tmp_path):
    path = _write_model_plugin(tmp_path / "plugin.py", "clear_model")
    consumer = ModelPluginConsumer()
    PluginManager.get_or_create([path]).consume(consumer, strict=True)
    assert get_model_spec("clear_model") is not None
    builtin_spec = get_model_spec("bailing_hybrid")

    consumer.rollback()

    assert get_model_spec("clear_model") is None
    assert get_model_spec("bailing_hybrid") == builtin_spec


def test_clear_only_forgets_process_manager(tmp_path):
    path = _write_model_plugin(tmp_path / "plugin.py", "manager_model")
    consumer = ModelPluginConsumer()
    PluginManager.get_or_create([path]).consume(consumer, strict=True)

    PluginManager.clear()

    # Consumers are caller-owned; the manager does not auto-rollback their state.
    assert get_model_spec("manager_model") is not None
    consumer.rollback()


def test_custom_consumer_is_created_and_owned_by_caller(tmp_path):
    path = tmp_path / "plugin.py"
    path.write_text(
        textwrap.dedent(
            """
            from torchturbo.engine.plugins import Plugin, register_plugin


            @register_plugin("generic")
            class Generic(Plugin):
                pass
            """
        )
    )
    manager = PluginManager([str(path)])
    seen: list[Plugin] = []

    class Consumer(PluginConsumer):
        def matches(self, plugin):
            return isinstance(plugin, Plugin)

        def consume(self, plugin):
            seen.append(plugin)

    manager.consume(Consumer(), strict=True)
    manager.consume(Consumer(), strict=True)
    assert len(seen) == 2
