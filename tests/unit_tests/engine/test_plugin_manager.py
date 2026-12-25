"""Tests for the process-wide PluginManager."""

from __future__ import annotations

import sys
import textwrap
from unittest.mock import Mock

import pytest
from transformers import AutoConfig, AutoModelForCausalLM

from torchturbo.engine.plugins import DatasetPlugin, ModelPlugin, PluginManager
from torchturbo.models import get_model, get_model_spec
from torchturbo.models.plugins import load_model_plugins


@pytest.fixture(autouse=True)
def _isolate_plugins(monkeypatch, isolated_plugin_manager, isolated_model_registry):
    monkeypatch.setattr(AutoConfig, "register", Mock())
    monkeypatch.setattr(AutoModelForCausalLM, "register", Mock())


def _write_model_plugin(path, name: str) -> str:
    path.write_text(
        textwrap.dedent(
            f"""
            from torchturbo.engine.plugins import ModelPlugin, register_plugin
            from torchturbo.models import TurboModel, TurboModelSpec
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


def test_model_consumer_registers_hf_classes_before_lookup(tmp_path):
    path = _write_model_plugin(tmp_path / "plugin.py", "plugin_model")
    manager = PluginManager.get_or_create([path])
    load_model_plugins([path])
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

    load_model_plugins(paths)

    assert get_model("first").config_class.model_type == "first"
    assert get_model("second").config_class.model_type == "second"
    assert get_model("first") is not get_model("second")


def test_model_registration_does_not_initialize_other_plugin_types(tmp_path):
    from torchturbo.engine.plugins import CheckpointExportPlugin

    path = tmp_path / "plugin.py"
    _write_model_plugin(path, "standalone")
    with path.open("a") as stream:
        stream.write(textwrap.dedent("""
            from torchturbo.engine.plugins import CheckpointExportPlugin, DatasetPlugin

            @register_plugin("dataset")
            class Dataset(DatasetPlugin):
                def __init__(self, config):
                    raise ValueError("bad dataset config")

            @register_plugin("export")
            class Export(CheckpointExportPlugin):
                def __init__(self, config):
                    raise ValueError("bad export config")
        """))

    load_model_plugins([str(path)])

    assert get_model("standalone") is not None
    manager = PluginManager.get_or_create()
    with pytest.raises(ValueError, match="bad dataset config"):
        manager.get_plugins(DatasetPlugin)
    with pytest.raises(ValueError, match="bad export config"):
        manager.get_plugins(CheckpointExportPlugin)


def test_lf_launcher_registers_plugin_before_adapter_activation(monkeypatch):
    import runpy
    from pathlib import Path
    from types import ModuleType

    import torchturbo
    from torchturbo.adapters.llamafactory_v0 import LlamaFactoryV0Adapter, RunExpPatch
    from torchturbo.engine import args
    from torchturbo.models import registry

    root = Path(__file__).resolve().parents[3]
    path = str(root / "tests" / "unit_tests" / "fixtures" / "model_plugin" / "plugin.py")
    launcher = root / "scripts" / "runs" / "run_lf.py"
    lf_args = ["--stage", "sft", "--dataset_dir", "data"]
    monkeypatch.setattr(sys, "argv", [str(launcher), "--tt_plugin", path, *lf_args])
    monkeypatch.setattr(args, "_current_torchturbo_args", None)
    monkeypatch.setattr(registry, "_MODELS", {})
    adapter = LlamaFactoryV0Adapter()
    monkeypatch.setattr(torchturbo, "get_adapter", lambda name: adapter)
    tuner = ModuleType("llamafactory.train.tuner")
    monkeypatch.setitem(sys.modules, tuner.__name__, tuner)
    run_exp = Mock()

    def patch_run_exp(self):
        assert args.get_torchturbo_args().plugins == [path]
        assert get_model_spec("example_vlm") is not None
        assert sys.modules["example_vlm.lf_template"].calls == 1
        tuner.run_exp = run_exp

    monkeypatch.setattr(RunExpPatch, "patch", patch_run_exp)
    runpy.run_path(str(launcher), run_name="__main__")

    run_exp.assert_called_once_with(args=lf_args)
    active_args = args.get_torchturbo_args()
    other_args = args.TorchTurboArgs(plugins=["other.py"])
    assert torchturbo.activate("llamafactory_v0", tt_args=other_args) is adapter
    assert args.get_torchturbo_args() is active_args
    AutoConfig.register.assert_called_once()
    assert sys.modules["example_vlm.lf_template"].calls == 1
    assert "example_vlm.swift_template" not in sys.modules


def test_repeated_plugin_registration_fails_without_replacing_model(tmp_path):
    path = _write_model_plugin(tmp_path / "plugin.py", "shared_model")
    load_model_plugins([path])
    spec = get_model_spec("shared_model")

    with pytest.raises(ValueError, match="Duplicate model registration 'shared_model'"):
        load_model_plugins([path])

    assert get_model_spec("shared_model") is spec
    AutoConfig.register.assert_called_once()
    AutoModelForCausalLM.register.assert_called_once()


def test_manager_fixes_bindings_before_consumption(tmp_path):
    path = _write_model_plugin(tmp_path / "plugin.py", "first_model")
    manager = PluginManager.get_or_create([path])
    plugin = manager.plugins[0]

    with pytest.raises(ValueError, match="already configured"):
        PluginManager.get_or_create([])
    assert PluginManager.get_or_create() is manager
    assert PluginManager.get_or_create([path, path]).plugins[0] is plugin


def test_empty_initial_bindings_cannot_be_replaced(tmp_path):
    manager = PluginManager.get_or_create()
    path = _write_model_plugin(tmp_path / "plugin.py", "late_model")
    with pytest.raises(ValueError, match="already configured"):
        PluginManager.get_or_create([path])
    assert PluginManager.get_or_create([]) is manager


def test_later_conflict_preserves_first_plugin(tmp_path):
    first = _write_model_plugin(tmp_path / "first.py", "shared_model")
    second = _write_model_plugin(tmp_path / "second.py", "shared_model")
    with pytest.raises(ValueError, match=r"first\.py.*second\.py"):
        load_model_plugins([first, second])

    assert get_model("shared_model") is AutoModelForCausalLM.register.call_args.args[1]
    AutoConfig.register.assert_called_once()
    AutoModelForCausalLM.register.assert_called_once()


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
