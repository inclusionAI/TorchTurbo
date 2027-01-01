import json

import pytest
from transformers import AutoConfig

from torchturbo.engine.config import EngineConfig
from torchturbo.models.ling3_3_flash.configuration_ling3_3_flash import (
    Ling33FlashConfig,
    Ling33FlashTextConfig,
    resolve_ling_config,
)
from torchturbo.models.ling3_3_flash.mfu import Ling33FlashFlops
from torchturbo.models.ling3_3_flash.model import (
    TurboLing33FlashForConditionalGeneration,
)
from torchturbo.models.registry import get_model

from .fixtures import make_variant_vlm_config


def test_release_defaults():
    config = Ling33FlashConfig()
    text = config.text_config
    assert config.model_type == "ling3_3_flash"
    assert text.model_type == "ling3_3_flash_text"
    assert (text.num_hidden_layers, text.hidden_size, text.intermediate_size) == (72, 4096, 10240)
    assert text.full_attention_layer_ids == list(range(7, 72, 8))
    assert len(text.linear_layer_ids) == 63
    assert (text.num_attention_heads, text.num_key_value_heads, text.q_lora_rank) == (64, 64, 1536)
    assert (text.num_experts, text.num_experts_per_tok, text.first_k_dense_replace) == (512, 8, 4)
    assert text.expert_swiglu_limit_list == text.share_expert_swiglu_limit_list == [0] * 64 + [10] * 8
    assert text.max_position_embeddings == 1048576
    assert text.kda_safe_gate and text.no_kda_lora and text.kda_lower_bound == -5.0
    assert (text.index_n_heads, text.index_head_dim, text.index_topk) == (32, 128, 2048)
    assert text.index_compress_ratio == 4 and text.csa_block_budget == 512
    assert text.index_weighted_pooling and text.indexer_rope_interleave
    assert text.to_dict()["index_k_norm_type"] == "LayerNorm"
    assert config.vision_config.out_hidden_size == 4608
    assert config.vision_config.disable_merger_proj
    assert config.vision_config.deepstack_visual_indexes == []


def test_explicit_settings_override_release_defaults():
    text = Ling33FlashTextConfig(
        q_lora_rank=None, indexer_k_norm_type="rmsnorm", index_weighted_pooling=False,
        indexer_rope_interleave=False, num_hidden_layers=2, layer_group_size=[1, 0],
    )
    assert text.q_lora_rank is None and text.index_k_norm_type == "rmsnorm"
    assert not text.index_weighted_pooling and not text.resolved_indexer_rope_interleave
    assert text.full_attention_layer_ids == [1]
    assert text.expert_swiglu_limit_list is None


@pytest.mark.parametrize("key", ["text_config", "llm_config"])
@pytest.mark.parametrize("norm", ["LayerNorm", "RMSNorm"])
def test_indexer_norm_alias_round_trip(tmp_path, key, norm):
    fields = Ling33FlashTextConfig().to_dict()
    del fields["index_k_norm_type"]
    fields["indexer_k_norm_type"] = norm.lower()
    config = Ling33FlashConfig(**{key: fields})
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())["text_config"]
    assert saved["index_k_norm_type"] == norm
    assert "indexer_k_norm_type" not in saved
    assert AutoConfig.from_pretrained(tmp_path).text_config.index_k_norm_type == norm.lower()


def test_indexer_norm_requires_one_consistent_value():
    fields = Ling33FlashTextConfig().to_dict()
    fields["indexer_k_norm_type"] = "layernorm"
    assert Ling33FlashConfig(text_config=fields).text_config.index_k_norm_type == "layernorm"
    fields["indexer_k_norm_type"] = "rmsnorm"
    with pytest.raises(ValueError, match="disagree"):
        Ling33FlashConfig(text_config=fields)
    del fields["index_k_norm_type"], fields["indexer_k_norm_type"]
    with pytest.raises(ValueError, match="Missing CSA fields.*index_k_norm_type"):
        Ling33FlashConfig(text_config=fields)


@pytest.mark.parametrize("ratio", [None, False, 0, -1, 1.5, 2, 8])
def test_reject_invalid_ratio(ratio):
    with pytest.raises(ValueError, match="index_compress_ratio"):
        make_variant_vlm_config(index_compress_ratio=ratio)


def test_loader_resolution(tmp_path):
    cfg = make_variant_vlm_config(hybrid=True)
    cfg.to_json_file(tmp_path / "config.json", use_diff=False)
    loaded = AutoConfig.from_pretrained(tmp_path, trust_remote_code=True)
    assert isinstance(loaded, Ling33FlashConfig)
    assert resolve_ling_config(loaded) is loaded
    assert loaded.model_type == "ling3_3_flash"
    assert isinstance(loaded.text_config, Ling33FlashTextConfig)
    assert loaded.text_config.model_type == "ling3_3_flash_text"
    assert loaded.text_config.to_dict()["index_k_norm_type"] == "LayerNorm"
    assert get_model(loaded.model_type) is TurboLing33FlashForConditionalGeneration
    assert get_model("bailing_moe_v3_vl") is not TurboLing33FlashForConditionalGeneration


@pytest.fixture
def official_checkpoint(tmp_path):
    fields = make_variant_vlm_config(
        hybrid=True, indexer_trainable=True, dsa_indexer_loss_coeff=0.25,
    ).to_dict()
    fields.pop("llm_config")
    fields["model_type"] = "bailing_moe_v3_vl"
    fields["text_config"]["model_type"] = "bailing_hybrid"
    fields["architectures"] = ["BailingMoeV3VLForConditionalGeneration"]
    fields["auto_map"] = {
        "AutoConfig": "configuration_bailing_moe_v3_3.BailingMoeV3VLConfig",
        "AutoModelForCausalLM": "modeling_bailing_moe_v3_3.BailingMoeV3VLForConditionalGeneration",
        "AutoProcessor": "processing_bailing.BailingProcessor",
    }
    (tmp_path / "config.json").write_text(json.dumps(fields))
    return tmp_path


def test_official_checkpoint_registration_is_only_changed_in_memory(official_checkpoint):
    path = official_checkpoint / "config.json"
    saved = path.read_bytes()
    source = AutoConfig.from_pretrained(official_checkpoint, trust_remote_code=False, attn_implementation="eager")
    original = source.to_dict()
    config = resolve_ling_config(source)
    assert isinstance(config, Ling33FlashConfig)
    assert get_model(config.model_type) is TurboLing33FlashForConditionalGeneration
    assert config.architectures == ["TurboLing33FlashForConditionalGeneration"]
    assert config.auto_map == {"AutoProcessor": source.auto_map["AutoProcessor"]}
    assert config._attn_implementation == "eager"
    assert config.text_config.model_type == "ling3_3_flash_text"
    assert config.text_config is config.llm_config
    assert config.text_config.indexer_trainable and config.text_config.dsa_indexer_loss_coeff == 0.25
    assert source.to_dict() == original
    assert path.read_bytes() == saved

    # Standalone DCP export passes the saved model config over the source checkpoint.
    restored = AutoConfig.from_pretrained(official_checkpoint, trust_remote_code=False, **config.to_dict())
    assert isinstance(restored, Ling33FlashConfig)
    assert isinstance(restored.text_config, Ling33FlashTextConfig)
    assert restored.text_config.indexer_trainable


def test_swift_resolves_official_checkpoint(official_checkpoint):
    pytest.importorskip("swift")
    from swift.model.model_meta import ModelInfo

    from torchturbo.models.ling3_3_flash.swift_template import Ling33FlashLoader

    info = ModelInfo("turbo_ling3_3_flash", str(official_checkpoint), None, 2048, None, None)
    loader = Ling33FlashLoader(info, None, model_kwargs={})
    loader.default_trust_remote_code = False
    assert isinstance(loader.get_config(info.model_dir), Ling33FlashConfig)


def test_lf_resolves_training_and_reference_configs(official_checkpoint):
    pytest.importorskip("llamafactory")
    from llamafactory import model
    from llamafactory.hparams import ModelArguments

    from torchturbo.models.ling3_3_flash.lf_template import get_patches

    args = ModelArguments(model_name_or_path=str(official_checkpoint), trust_remote_code=False)
    original = model.load_config
    patch, = get_patches()
    patch.patch(None)
    try:
        assert isinstance(model.loader.load_config(args), Ling33FlashConfig)
        assert isinstance(model.load_config(args), Ling33FlashConfig)
    finally:
        patch.revert()
    assert model.loader.load_config is model.load_config is original


@pytest.mark.parametrize("text_config", [{}, {"index_compress_ratio": None}, {"index_compress_ratio": 1}])
def test_plain_bailing_keeps_its_registration(text_config):
    config = AutoConfig.for_model("bailing_moe_v3_vl", text_config=text_config)
    assert resolve_ling_config(config) is config


@pytest.mark.parametrize("trainable, coeff", [(False, 0.0), (True, 0.25)])
def test_init_context_uses_checkpoint_indexer_settings(tmp_path, trainable, coeff):
    config = make_variant_vlm_config(
        num_nextn_predict_layers=1,
        indexer_trainable=trainable,
        dsa_indexer_loss_coeff=coeff,
    )
    config.to_json_file(tmp_path / "config.json", use_diff=False)
    loaded = AutoConfig.from_pretrained(tmp_path)
    with TurboLing33FlashForConditionalGeneration.init_context(loaded, EngineConfig()):
        assert loaded.text_config.num_nextn_predict_layers == 0
        model = TurboLing33FlashForConditionalGeneration(loaded)

    for layer in model.model.layers:
        assert layer.attention.config.dsa_indexer_loss_coeff == coeff
        assert all(p.requires_grad is trainable for p in layer.attention.indexer.parameters())


def test_reject_string_indexer_flag():
    with pytest.raises(TypeError, match="indexer_trainable must be a bool"):
        make_variant_vlm_config(indexer_trainable="false", dsa_indexer_loss_coeff=0.1)


def test_hybrid_flops():
    flops = Ling33FlashFlops(make_variant_vlm_config(hybrid=True), None)
    assert (flops.n_mla, flops.n_kda) == (1, 1)
    assert not flops._layer_is_mla(0) and flops._layer_is_mla(1)
