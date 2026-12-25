"""Exercise real third-party registries in fresh processes."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch

import pytest


ROOT = Path(__file__).resolve().parents[3]
PLUGIN = ROOT / "tests" / "unit_tests" / "fixtures" / "model_plugin" / "plugin.py"


@pytest.mark.parametrize("framework", ["engine", "msswift"])
def test_model_plugin_registration(framework, tmp_path):
    if framework == "msswift":
        pytest.importorskip("swift")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), *sys.path])
    subprocess.run(
        [sys.executable, __file__, framework, str(tmp_path)],
        cwd=ROOT,
        env=env,
        check=True,
    )


def _check_engine(model_dir):
    from transformers import AutoConfig, AutoModelForCausalLM

    from unit_tests.engine.test_core import DummyBackend
    from torchturbo.engine import (
        EngineConfig,
        TorchTurboEngine,
        register_backend,
    )
    from torchturbo.models import get_all_models, get_model, get_model_spec
    from torchturbo.plugins import get_plugin_manager
    from torchturbo.runtime.cpu import CpuRuntime

    paths = [str(PLUGIN)]
    register_backend("fsdp2", DummyBackend)
    with patch("torchturbo.engine.core.get_device_runtime", CpuRuntime):
        engine = TorchTurboEngine(EngineConfig(plugin_paths=paths))
        assert engine.plugin_manager is get_plugin_manager()

        from example_vlm.model import ExampleConfig, ExampleModel

        assert get_model("example_vlm") is get_model("example") is ExampleModel
        assert get_model_spec("example").is_multimodal
        assert "example_vlm" not in get_all_models()
        config = AutoConfig.for_model("example_vlm")
        assert isinstance(config, ExampleConfig)
        assert isinstance(AutoModelForCausalLM.from_config(config), ExampleModel)
        config.save_pretrained(model_dir)

        model = engine.build_model(model_dir, load_weights=False)
    assert isinstance(model, ExampleModel)
    assert model.projection.weight.device.type == "cpu"


def _check_swift(model_dir):
    import torchturbo
    from swift.arguments import BaseArguments
    from swift.utils import parse_args

    launcher = ROOT / "scripts" / "runs" / "run_swift.py"
    swift_args = ["--model", model_dir, "--model_type", "turbo_example", "--template", "qwen3_5"]
    sys.argv = [str(launcher), "--tt_plugin", str(PLUGIN), *swift_args]

    def parse_model():
        from example_vlm.model import ExampleConfig

        assert sys.argv[1:] == swift_args
        ExampleConfig().save_pretrained(model_dir)
        args, remaining = parse_args(BaseArguments, sys.argv[1:])
        assert not remaining
        assert args.model_meta.is_multimodal
        assert args.model_meta.tags == ["example_hook"]
        assert "example_vlm.lf_template" not in sys.modules
        assert torchturbo.activate("msswift").is_active

    with patch("swift.pipelines.train.sft.sft_main", side_effect=parse_model) as main:
        runpy.run_path(str(launcher), run_name="__main__")
        main.assert_called_once_with()


if __name__ == "__main__":
    if sys.argv[1] == "engine":
        _check_engine(sys.argv[2])
    else:
        _check_swift(sys.argv[2])
