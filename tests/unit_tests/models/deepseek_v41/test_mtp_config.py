"""Text SFT loading from checkpoints that also contain MTP layers."""

import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.checkpoint.format import CheckpointFormat
from torchturbo.engine.checkpoint.layout import HF_INDEX_FILE, HF_MODEL_DIR
from torchturbo.engine.config import EngineConfig, MTPConfig, MixedPrecisionPolicy
from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM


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


def test_disabling_mtp_updates_decoder_ratios_once(config):
    config.num_nextn_predict_layers = 2
    config.text_config.compress_ratios.extend([1, 0])
    config.num_nextn_predict_layers = 0
    assert config.text_config.compress_ratios == [0, 2, 2]
    config.num_nextn_predict_layers = 0
    assert config.text_config.compress_ratios == [0, 2, 2]


@pytest.mark.parametrize(
    ("ratios", "expected"),
    [
        ([0, 2, 2, 4], [0, 2, 2]),
        ([2, 2, 2, 4], [2, 2, 2, 4]),
        ([0, 2, 2, 4, 4], [0, 2, 2, 4, 4]),
    ],
)
def test_sync_only_removes_matching_mtp_ratio_suffix(config, ratios, expected):
    source = {"num_nextn_predict_layers": 1, "compress_ratios": ratios}
    config.sync_mtp_export_fields(source)
    assert source["compress_ratios"] == expected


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


@pytest.mark.parametrize("include_mtp_ratios", [False, True])
def test_engine_loads_checkpoint_with_mtp_weights(
    model, model_path, tmp_path, monkeypatch, include_mtp_ratios, node_group,
):
    from torchturbo.engine.backends.fsdp2.checkpoint import weight_loader

    model.save_pretrained(model_path, max_shard_size="8KB")
    config_path = model_path / "config.json"
    checkpoint_config = json.loads(config_path.read_text())
    decoder_ratios = checkpoint_config["text_config"]["compress_ratios"]
    checkpoint_config["text_config"].update(
        num_nextn_predict_layers=3,
        dspark_block_size=5,
        compress_ratios=decoder_ratios + ([0, 0, 0] if include_mtp_ratios else []),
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

    # Verify the actual export before any loader can normalize its configuration.
    checkpoint_config["text_config"].update(num_nextn_predict_layers=0, compress_ratios=decoder_ratios)
    assert json.loads((exported_path / "config.json").read_text()) == checkpoint_config
    exported_config = DeepseekV41Config.from_pretrained(exported_path)
    assert exported_config.text_config.num_nextn_predict_layers == 0
    assert exported_config.text_config.compress_ratios == decoder_ratios
    reloaded = AutoModelForCausalLM.from_pretrained(exported_path)
    torch.testing.assert_close(reloaded.state_dict(), model.state_dict(), atol=0, rtol=0)

    reload_engine = TorchTurboEngine(EngineConfig(mixed_precision=MixedPrecisionPolicy.FP32))
    restored = reload_engine.prepare_model(str(exported_path))
    torch.testing.assert_close(restored.state_dict(), prepared.state_dict(), atol=0, rtol=0)
