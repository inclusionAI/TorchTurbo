"""Tests for the FSDP2 HF export config."""

import json
import os
from types import SimpleNamespace

os.environ.setdefault("TORCH_TURBO_DISABLE", "1")

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from transformers import PretrainedConfig

from torchturbo.engine.backends.fsdp2.checkpoint.weight_saver import (
    ShardedParamManager,
    _sync_mtp_layer_count,
)
from torchturbo.engine.config import EngineConfig
from torchturbo.models.bailing_hybrid.model import BailingV3WeightConverter
from torchturbo.models.bailing_moe_v3_vl.configuration_bailing_moe_v3_vl import (
    BailingMoeV3VLConfig,
)
from torchturbo.models.bailing_moe_v3_vl.model import BailingVLWeightConverter
from torchturbo.models.base import TurboModel
from torchturbo.models.kimi_k25.configuration_kimi_k25 import KimiK25Config
from torchturbo.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
)
from torchturbo.models.weight_converter import BaseWeightConverter
from torchturbo.runtime.cpu import CpuRuntime


def _disable_mtp(config):
    """Apply the config changes of model construction with MTP disabled."""
    with TurboModel.init_context(config, EngineConfig()):
        pass


@pytest.mark.parametrize(
    ("make_config", "mtp_paths"),
    [
        (
            lambda: PretrainedConfig(num_nextn_predict_layers=2),
            [("num_nextn_predict_layers",)],
        ),
        (
            lambda: Qwen3_5MoeTextConfig(mtp_num_hidden_layers=2),
            [("mtp_num_hidden_layers",)],
        ),
        (
            lambda: Qwen3_5MoeConfig(text_config={"mtp_num_hidden_layers": 2}),
            [("text_config", "mtp_num_hidden_layers")],
        ),
        (
            lambda: BailingMoeV3VLConfig(text_config={"num_nextn_predict_layers": 2}),
            [
                ("text_config", "num_nextn_predict_layers"),
                ("llm_config", "num_nextn_predict_layers"),
            ],
        ),
    ],
    ids=["top_level", "mtp_num_hidden_layers", "text_config_alias", "text_and_llm_config"],
)
def test_disabled_mtp_updates_only_the_mtp_layer_count(tmp_path, make_config, mtp_paths):
    config = make_config()
    # Reverse the key order so the test also checks that it is preserved.
    source = dict(reversed(list(config.to_dict().items())))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(source))
    _disable_mtp(config)

    _sync_mtp_layer_count(config_path, config.to_dict())

    expected = json.loads(json.dumps(source))
    for *parents, key in mtp_paths:
        section = expected
        for parent in parents:
            section = section[parent]
        assert section[key] == 2
        section[key] = 0
    assert json.dumps(json.loads(config_path.read_text())) == json.dumps(expected)


@pytest.mark.parametrize(
    "source",
    [
        {"use_cache": True, "num_nextn_predict_layers": 0, "model_type": "test"},
        {"use_cache": True, "model_type": "test"},
    ],
    ids=["matching_count", "no_mtp_field"],
)
def test_unchanged_mtp_layer_count_keeps_the_source_bytes(tmp_path, source):
    config_path = tmp_path / "config.json"
    # Non-default formatting, so any rewrite would change the bytes.
    config_path.write_text(json.dumps(source, separators=(",", ":")))
    original = config_path.read_bytes()
    runtime_config = {"model_type": "test", "num_nextn_predict_layers": 0, "use_cache": False}

    _sync_mtp_layer_count(config_path, runtime_config)

    assert config_path.read_bytes() == original


def test_mtp_layer_count_is_read_where_the_source_declares_it(tmp_path):
    # Kimi-K2.5 has no top-level MTP property, so training keeps the nested value.
    config = KimiK25Config(text_config={"num_nextn_predict_layers": 1})
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict(), separators=(",", ":")))
    original = config_path.read_bytes()
    _disable_mtp(config)

    _sync_mtp_layer_count(config_path, config.to_dict())

    assert config_path.read_bytes() == original


def test_hf_export_copies_the_source_config(tmp_path):
    source = tmp_path / "source"
    PretrainedConfig(num_nextn_predict_layers=1, use_cache=True).save_pretrained(source)
    (source / "tokenizer_config.json").write_text("{}")
    config = PretrainedConfig.from_pretrained(source)
    # Activation checkpointing disables the KV cache during training.
    config.use_cache = False
    _disable_mtp(config)

    saver = ShardedParamManager.__new__(ShardedParamManager)
    saver.rank = 0
    saver.world_size = 1
    saver.sharded_param_groups = []
    saver.local_params = set()
    saver.src_path = source
    saver.processing_class = None
    saver.model = SimpleNamespace(config=config)
    saver.param_converter = BaseWeightConverter.__new__(BaseWeightConverter)
    saver._src_weight_map = {}
    saver._src_metadata = {}
    export = tmp_path / "export"
    export.mkdir()
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1
    )
    try:
        saver.save_hf({}, export)
    finally:
        dist.destroy_process_group()

    expected = json.loads((source / "config.json").read_text())
    expected["num_nextn_predict_layers"] = 0
    assert json.loads((export / "config.json").read_text()) == expected
    assert (export / "tokenizer_config.json").read_text() == "{}"
    assert (export / "model.safetensors.index.json").is_file()


@pytest.mark.parametrize("vl", [False, True], ids=["hybrid", "vl"])
def test_bailing_mtp_export_checks_converted_keys_before_publishing(tmp_path, vl):
    source = tmp_path / "source"
    text = dict(num_hidden_layers=1, layer_group_size=1, num_nextn_predict_layers=1)
    model = nn.Module()
    model.config = BailingMoeV3VLConfig(text_config=text) if vl else PretrainedConfig(**text)
    model.config.save_pretrained(source)
    model.all_tied_weights_keys = {}
    model.model = nn.Module()
    tail = nn.Module()
    tail.eh_proj = nn.Linear(4, 2, bias=False)
    tail.mlp = nn.Module()
    tail.mlp.router = nn.Linear(2, 2, bias=False)
    tail.mlp.router.register_buffer("expert_bias", torch.zeros(2))
    model.model.layers = nn.ModuleList([nn.Identity(), tail])

    expected = {
        "model.layers.1.eh_proj.weight": tail.eh_proj.weight,
        "model.layers.1.mlp.gate.weight": tail.mlp.router.weight,
        "model.layers.1.mlp.gate.expert_bias": tail.mlp.router.expert_bias,
    }
    save_file(expected, source / "model.safetensors")
    index = "model.safetensors.index.json"
    weight_map = dict.fromkeys(expected, "model.safetensors")
    (source / index).write_text(json.dumps({"weight_map": weight_map}))
    dist.init_process_group("gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("edp", "ep"))
        context = {"ep": {"ep_group": mesh["ep"].get_group(), "ep_rank": 0, "ep_size": 1}}
        converter_cls = BailingVLWeightConverter if vl else BailingV3WeightConverter
        converter = converter_cls(model, context, source)
        saver = ShardedParamManager(model, 0, mesh, converter, CpuRuntime(), path=source)
        state = saver.get_local_hf_state_dict()
        export = tmp_path / "complete"
        export.mkdir()
        saver.save_hf(state, export)
        written = json.loads((export / index).read_text())["weight_map"]
        assert written.keys() == expected.keys()
        for key, filename in written.items():
            torch.testing.assert_close(load_file(export / filename)[key], expected[key])

        # Simulate a writer skipping the predictor projection.
        saver.sharded_param_groups = [
            [key for key in group if key != "model.layers.1.eh_proj.weight"]
            for group in saver.sharded_param_groups
        ]
        incomplete = tmp_path / "incomplete"
        incomplete.mkdir()
        with pytest.raises(RuntimeError, match="missing MTP weights.*eh_proj"):
            saver.save_hf(state, incomplete)
        assert not (incomplete / index).exists()
        with pytest.raises(RuntimeError, match="missing MTP layer"):
            converter.validate_hf_export({}, {})
        converter.config.num_nextn_predict_layers = 0
        converter.validate_hf_export(weight_map, {})
    finally:
        dist.destroy_process_group()
