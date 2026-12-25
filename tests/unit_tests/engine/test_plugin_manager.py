"""Tests for the process-wide PluginManager."""

from __future__ import annotations

import sys
import textwrap
from unittest.mock import Mock

import pytest
from transformers import AutoConfig, AutoModelForCausalLM

from torchturbo.dataset import DatasetPlugin
from torchturbo.models import ModelPlugin, get_model, get_model_spec
from torchturbo.plugins import PluginManager, get_plugin_manager


@pytest.fixture(autouse=True)
def _isolate_plugins(monkeypatch, isolated_plugin_manager, isolated_model_registry):
    monkeypatch.setattr(AutoConfig, "register", Mock())
    monkeypatch.setattr(AutoModelForCausalLM, "register", Mock())


def _write_model_plugin(path, name: str) -> str:
    path.write_text(
        textwrap.dedent(
            f"""
            from torchturbo.models import ModelPlugin, TurboModel, TurboModelSpec
            from torchturbo.plugins import register_plugin
            from transformers import PretrainedConfig, PreTrainedModel


            class Config(PretrainedConfig):
                model_type = {name!r}


            class Model(TurboModel, PreTrainedModel):
                config_class = Config
                is_diffusion_model = True


            @register_plugin({name!r})
            class TestModelPlugin(ModelPlugin):
                def get_model_specs(self):
                    return [TurboModelSpec(name={name!r}, model_cls=Model)]
            """
        )
    )
    return str(path)


def test_model_hook_registers_hf_classes_on_load(tmp_path):
    path = _write_model_plugin(tmp_path / "plugin.py", "plugin_model")
    manager = get_plugin_manager()
    manager.load([path])
    assert len(manager.get_plugins(ModelPlugin)) == 1

    spec = get_model_spec("plugin_model")
    assert spec is not None
    config_cls = spec.config_cls
    model_cls = spec.model_cls
    AutoConfig.register.assert_called_once_with("plugin_model", config_cls, exist_ok=True)
    AutoModelForCausalLM.register.assert_called_once_with(config_cls, model_cls, exist_ok=True)
    assert model_cls.is_diffusion_model is True
    assert get_model(spec.name) is model_cls


def test_same_filename_plugins_register_their_own_model_classes(tmp_path):
    paths = []
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        paths.append(_write_model_plugin(directory / "plugin.py", name))

    get_plugin_manager().load(paths)

    assert get_model("first").config_class.model_type == "first"
    assert get_model("second").config_class.model_type == "second"
    assert get_model("first") is not get_model("second")


def test_model_registration_does_not_initialize_other_plugin_types(tmp_path):
    from torchturbo.engine.checkpoint import CheckpointExportPlugin

    path = tmp_path / "plugin.py"
    _write_model_plugin(path, "standalone")
    with path.open("a") as stream:
        stream.write(textwrap.dedent("""
            from torchturbo.dataset import DatasetPlugin
            from torchturbo.engine.checkpoint import CheckpointExportPlugin

            @register_plugin("dataset")
            class Dataset(DatasetPlugin):
                def __init__(self, config):
                    raise ValueError("bad dataset config")

            @register_plugin("export")
            class Export(CheckpointExportPlugin):
                def __init__(self, config):
                    raise ValueError("bad export config")
        """))

    get_plugin_manager().load([str(path)])

    assert get_model("standalone") is not None
    manager = get_plugin_manager()
    with pytest.raises(ValueError, match="bad dataset config"):
        manager.get_plugins(DatasetPlugin)
    with pytest.raises(ValueError, match="bad export config"):
        manager.get_plugins(CheckpointExportPlugin)


def test_lf_launcher_registers_plugin_before_adapter_activation(monkeypatch, tmp_path):
    import runpy
    from pathlib import Path
    from types import ModuleType

    import torchturbo
    from torchturbo.adapters.llamafactory_v0 import LlamaFactoryV0Adapter, RunExpPatch
    from torchturbo.engine import args
    from torchturbo.models import registry
    from torchturbo.registry import registry as adapter_registry

    root = Path(__file__).resolve().parents[3]
    path = str(root / "tests" / "unit_tests" / "fixtures" / "model_plugin" / "plugin.py")
    launcher = root / "scripts" / "runs" / "run_lf.py"
    lf_args = ["--stage", "sft", "--dataset_dir", "data"]
    monkeypatch.setattr(sys, "argv", [str(launcher), "--tt_plugin", path, *lf_args])
    monkeypatch.setattr(args, "_current_torchturbo_args", None)
    monkeypatch.setattr(registry, "_MODELS", {})
    adapter = LlamaFactoryV0Adapter()
    monkeypatch.setattr(adapter_registry, "_adapters", {"llamafactory_v0": (adapter, 0)})
    tuner = ModuleType("llamafactory.train.tuner")
    monkeypatch.setitem(sys.modules, tuner.__name__, tuner)
    run_exp = Mock()

    def patch_run_exp(self):
        assert args.get_torchturbo_args().plugins == [path]
        assert get_model_spec("example_vlm") is not None
        assert sys.modules["example_vlm.lf_template"].calls == 1
        tuner.run_exp = run_exp

    monkeypatch.setattr(RunExpPatch, "patch", patch_run_exp)
    try:
        runpy.run_path(str(launcher), run_name="__main__")

        run_exp.assert_called_once_with(args=lf_args)
        # Re-activating with the same args is idempotent.
        assert torchturbo.activate("llamafactory_v0") is adapter
        AutoConfig.register.assert_called_once()
        assert sys.modules["example_vlm.lf_template"].calls == 1
        assert "example_vlm.swift_template" not in sys.modules

        # Re-activating with a new plugin incrementally registers it on the active adapter.
        extra = _write_model_plugin(tmp_path / "extra.py", "extra_model")
        extra_args = args.TorchTurboArgs(plugins=[extra])
        assert torchturbo.activate("llamafactory_v0", tt_args=extra_args) is adapter
        assert args.get_torchturbo_args() is extra_args
        assert get_model("extra_model") is not None
    finally:
        adapter.deactivate()


def test_activate_before_plugin_load_notifies_lf_adapter(monkeypatch, tmp_path):
    from types import ModuleType
    from importlib.machinery import ModuleSpec

    from torchturbo.adapters.llamafactory_v0 import LlamaFactoryV0Adapter, RunExpPatch
    from torchturbo.models import registry
    from torchturbo.models.qwen3_5_moe.lf_template import Qwen35DummyMediaPatch
    from torchturbo.registry import registry as adapter_registry

    monkeypatch.setattr(RunExpPatch, "patch", lambda self: None)
    monkeypatch.setattr(registry, "_MODELS", {})

    calls: list[str] = []
    lf_mod = ModuleType("late_pkg.lf_template")
    lf_mod.__spec__ = ModuleSpec(lf_mod.__name__, loader=None)
    lf_mod.get_patches = lambda: [Qwen35DummyMediaPatch()]
    lf_mod.register = lambda: calls.append("registered")
    monkeypatch.setitem(sys.modules, lf_mod.__name__, lf_mod)

    plugin_path = tmp_path / "late_plugin.py"
    plugin_path.write_text(
        textwrap.dedent(
            """
            from transformers import PretrainedConfig, PreTrainedModel
            from torchturbo.models import ModelPlugin, TurboModel, TurboModelSpec
            from torchturbo.plugins import register_plugin

            class LateConfig(PretrainedConfig):
                model_type = "late_model"

            class LateModel(TurboModel, PreTrainedModel):
                config_class = LateConfig

            @register_plugin("late")
            class LatePlugin(ModelPlugin):
                def get_model_specs(self):
                    return [TurboModelSpec(name="late_model", model_cls=LateModel, template_package="late_pkg")]
            """
        )
    )

    adapter = LlamaFactoryV0Adapter()
    monkeypatch.setattr(adapter_registry, "_adapters", {"llamafactory_v0": (adapter, 0)})
    try:
        adapter.activate()

        get_plugin_manager().load([str(plugin_path)])

        assert calls == ["registered"]
        assert any(isinstance(p, Qwen35DummyMediaPatch) for p in adapter._patches)
    finally:
        adapter.deactivate()


def test_activate_before_plugin_load_notifies_msswift_adapter_while_active(
    monkeypatch, tmp_path
):
    from torchturbo.adapters.msswift import MSSwiftAdapter, model_registry, stages
    from torchturbo.registry import registry as adapter_registry

    seen: list[list[str] | None] = []
    monkeypatch.setattr(
        model_registry,
        "register_turbo_models_to_swift",
        lambda specs=None: seen.append(
            None if specs is None else [spec.name for spec in specs]
        ),
    )
    monkeypatch.setattr(model_registry, "register_turbo_trainers_to_swift", Mock())
    monkeypatch.setattr(stages, "iter_stages", lambda: ())

    adapter = MSSwiftAdapter()
    monkeypatch.setattr(adapter_registry, "_adapters", {"msswift": (adapter, 0)})
    adapter.activate()
    assert seen == [None]

    first = _write_model_plugin(tmp_path / "first.py", "late_swift_model")
    get_plugin_manager().load([first])
    assert seen[-1] == ["late_swift_model"]

    adapter.deactivate()
    second = _write_model_plugin(tmp_path / "second.py", "after_deactivate_model")
    get_plugin_manager().load([second])
    assert len(seen) == 2


def test_repeated_load_is_idempotent_while_separate_manager_rejects_duplicate(tmp_path):
    path = _write_model_plugin(tmp_path / "plugin.py", "shared_model")
    manager = get_plugin_manager()
    manager.load([path])
    spec = get_model_spec("shared_model")

    # Loading the same binding again on the process manager is an idempotent no-op.
    manager.load([path])
    assert get_model_spec("shared_model") is spec
    AutoConfig.register.assert_called_once()
    AutoModelForCausalLM.register.assert_called_once()

    # A separate PluginManager trying to re-register the same model still fails.
    with pytest.raises(ValueError, match="Duplicate model registration 'shared_model'"):
        PluginManager([path])

    assert get_model_spec("shared_model") is spec
    AutoConfig.register.assert_called_once()
    AutoModelForCausalLM.register.assert_called_once()


def test_manager_loads_bindings_incrementally_and_idempotently(tmp_path):
    first = _write_model_plugin(tmp_path / "first.py", "first_model")
    second = _write_model_plugin(tmp_path / "second.py", "second_model")

    manager = get_plugin_manager()
    assert manager.entries == []

    manager.load([first])
    first_plugin = manager.get_plugins(ModelPlugin)[0]
    assert manager.entries == [first]
    assert get_model("first_model") is not None

    manager.load([first, second])
    assert manager.entries == [first, second]
    assert manager.get_plugins(ModelPlugin)[0] is first_plugin
    assert get_model("second_model") is not None

    # Repeated call does not re-register or duplicate entries.
    manager.load([second, first])
    assert manager.entries == [first, second]
    assert AutoConfig.register.call_count == 2


def test_later_conflict_preserves_first_plugin_and_does_not_record_failed_binding(tmp_path):
    first = _write_model_plugin(tmp_path / "first.py", "shared_model")
    second = _write_model_plugin(tmp_path / "second.py", "shared_model")
    manager = get_plugin_manager()

    with pytest.raises(ValueError, match=r"first\.py.*second\.py"):
        manager.load([first, second])

    assert manager.entries == [first]
    assert get_model("shared_model") is AutoModelForCausalLM.register.call_args.args[1]
    AutoConfig.register.assert_called_once()
    AutoModelForCausalLM.register.assert_called_once()

    # Retrying the conflicting binding still fails rather than being skipped.
    with pytest.raises(ValueError, match=r"first\.py.*second\.py"):
        manager.load([second])


def test_swift_dataset_registration_skips_failed_plugin():
    from types import SimpleNamespace

    from torchturbo.adapters.msswift.plugins import DatasetPluginBridge

    class Broken(DatasetPlugin):
        def dataset_names(self):
            raise RuntimeError("bad dataset")

    class Provided(DatasetPlugin):
        def dataset_names(self):
            return ["train"]

        def provides_dataset(self, name):
            return True

    plugin = Provided()
    bridge = DatasetPluginBridge([Broken(), plugin])
    assert bridge.resolve_dataset(SimpleNamespace(dataset=["train"])) == ("train", plugin)


def test_engine_plugins_compat_reexports():
    import torchturbo.engine as engine_pkg
    import torchturbo.engine.plugins as compat
    from torchturbo.dataset.plugins import DatasetPlugin as CanonicalDatasetPlugin
    from torchturbo.dataset.plugins import DatasetPrepareContext
    from torchturbo.engine.checkpoint.plugins import CheckpointExportPlugin
    from torchturbo.ops.plugins import OpPlugin
    from torchturbo.plugins import Plugin, register_plugin

    assert compat.Plugin is engine_pkg.Plugin is Plugin
    assert compat.PluginManager is engine_pkg.PluginManager is PluginManager
    assert compat.register_plugin is engine_pkg.register_plugin is register_plugin
    assert compat.OpPlugin is engine_pkg.OpPlugin is OpPlugin
    assert compat.DatasetPlugin is engine_pkg.DatasetPlugin is CanonicalDatasetPlugin
    assert compat.DatasetPrepareContext is engine_pkg.DatasetPrepareContext is DatasetPrepareContext
    assert compat.CheckpointExportPlugin is CheckpointExportPlugin
