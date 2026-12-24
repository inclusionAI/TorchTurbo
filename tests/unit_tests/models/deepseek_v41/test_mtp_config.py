"""Text SFT loading from checkpoints that also contain MTP layers."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.args import parse_torchturbo_args
from torchturbo.engine.checkpoint.format import CheckpointFormat
from torchturbo.engine.checkpoint.layout import HF_INDEX_FILE, HF_MODEL_DIR
from torchturbo.engine.config import EngineConfig, MTPConfig, MixedPrecisionPolicy, build_from_args
from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM
from torchturbo.runtime import TurboDevice


@pytest.mark.parametrize("include_mtp_ratios", [False, True])
def test_mtp_disabled_normalizes_ratios_before_fusion_and_meta_build(config, monkeypatch, include_mtp_ratios):
    from torchturbo.models.deepseek_v41 import model, npu

    raw = config.to_dict()
    decoder_ratios = [0, 2, 2, *([0] * 37)]
    raw["text_config"].update(
        num_hidden_layers=40,
        num_nextn_predict_layers=3,
        compress_ratios=decoder_ratios + ([0, 0, 0] if include_mtp_ratios else []),
    )
    config = DeepseekV41Config.from_dict(raw)
    original_ratios = config.text_config.compress_ratios
    monkeypatch.setattr(model, "get_device_runtime", lambda: SimpleNamespace(turbo_device=TurboDevice.NPU))

    def resolve_fused_ops(text, _engine):
        assert text.compress_ratios == decoder_ratios
        assert text.num_nextn_predict_layers == 3
        if not include_mtp_ratios:
            assert text.compress_ratios is original_ratios
        return npu.NpuFusionPlan(())

    monkeypatch.setattr(npu, "resolve_fused_ops", resolve_fused_ops)
    args, _ = parse_torchturbo_args(["--tt_enable_mtp", "false"])
    with TurboDeepseekV41ForCausalLM.init_context(config, build_from_args(args)), torch.device("meta"):
        prepared = TurboDeepseekV41ForCausalLM._from_config(config)

    assert len(prepared.layers) == 40
    assert prepared.embed.weight.is_meta
    assert config.text_config.num_nextn_predict_layers == 0
    assert config.text_config.compress_ratios == decoder_ratios


@pytest.mark.parametrize("num_mtp,ratios", [(3, []), (3, [0, 2]), (3, [0, 2, 2, 0]), (0, [0, 2, 2, 0])])
def test_mtp_disabled_rejects_invalid_ratio_lengths(config, num_mtp, ratios):
    raw = config.to_dict()
    raw["text_config"].update(num_nextn_predict_layers=num_mtp, compress_ratios=ratios)
    config = DeepseekV41Config.from_dict(raw)
    with pytest.raises(ValueError, match="compress_ratios"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
            pytest.fail("Invalid compression ratios reached model construction.")


def test_unspecified_ratios_keep_decoder_defaults(config):
    raw = config.to_dict()
    raw["text_config"].pop("compress_ratios")
    restored = DeepseekV41Config.from_dict(raw)
    assert restored.text_config.compress_ratios == [0, 0, 0]


def test_mtp_enabled_is_unsupported(config):
    config.text_config.num_nextn_predict_layers = 1
    config.text_config.compress_ratios.append(0)
    with pytest.raises(NotImplementedError, match="supports the text backbone only"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig(mtp=MTPConfig(enabled=True))):
            pytest.fail("MTP reached model construction.")


def test_model_constructor_still_requires_one_ratio_per_decoder(config):
    config.text_config.compress_ratios.append(0)
    with pytest.raises(ValueError, match="one ratio per decoder layer"), torch.device("meta"):
        TurboDeepseekV41ForCausalLM._from_config(config)


def test_engine_loads_checkpoint_with_mtp_weights(model, model_path, tmp_path, monkeypatch):
    from torchturbo.engine.backends.fsdp2.checkpoint import weight_loader

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("The CPU Engine case requires Gloo and real FSDP2.")
    model.save_pretrained(model_path, max_shard_size="8KB")
    config_path = model_path / "config.json"
    checkpoint_config = json.loads(config_path.read_text())
    decoder_ratios = checkpoint_config["text_config"]["compress_ratios"]
    checkpoint_config["text_config"].update(
        num_nextn_predict_layers=3,
        compress_ratios=[*decoder_ratios, 0, 0, 0],
    )
    source_config_json = json.dumps(checkpoint_config)
    config_path.write_text(source_config_json)
    index_path = model_path / HF_INDEX_FILE
    index = json.loads(index_path.read_text())
    mtp_shard = "mtp.safetensors"
    mtp_tensor = torch.ones_like(model.layers[1].attn.q_norm.weight)
    mtp_weights = {f"mtp.{stage}.attn.q_norm.weight": mtp_tensor.clone() for stage in range(3)}
    save_file(mtp_weights, model_path / mtp_shard)
    index["weight_map"].update(dict.fromkeys(mtp_weights, mtp_shard))
    index["metadata"]["total_size"] += len(mtp_weights) * mtp_tensor.numel() * mtp_tensor.element_size()
    index_path.write_text(json.dumps(index))

    load_file = weight_loader.load_file

    def load_decoder_shard(filename, *args, **kwargs):
        assert not str(filename).endswith(mtp_shard)
        return load_file(filename, *args, **kwargs)

    monkeypatch.setattr(weight_loader, "load_file", load_decoder_shard)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        engine = TorchTurboEngine(EngineConfig(mixed_precision=MixedPrecisionPolicy.FP32))
        prepared = engine.prepare_model(str(model_path))
        assert prepared.config.text_config.num_nextn_predict_layers == 0
        assert prepared.config.text_config.compress_ratios == decoder_ratios
        torch.testing.assert_close(prepared.embed.weight.full_tensor(), model.embed.weight, atol=0, rtol=0)
        exported_path = tmp_path / "exported"
        engine.save_model(prepared, str(exported_path), format=CheckpointFormat.HF)
        exported_path /= HF_MODEL_DIR
        exported_index = json.loads((exported_path / HF_INDEX_FILE).read_text())
        assert exported_index["weight_map"].keys() == index["weight_map"].keys() - mtp_weights.keys()
        assert config_path.read_text() == source_config_json

        exported_config = DeepseekV41Config.from_pretrained(exported_path)
        assert exported_config.text_config.num_nextn_predict_layers == 0
        assert exported_config.text_config.compress_ratios == decoder_ratios
        reloaded = AutoModelForCausalLM.from_pretrained(exported_path)
        torch.testing.assert_close(reloaded.embed.weight, model.embed.weight, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()
