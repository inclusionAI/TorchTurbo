import pytest
from transformers import AutoConfig

from torchturbo.engine.config import EngineConfig
from torchturbo.models.ling3_3_flash.configuration_ling3_3_flash import (
    Ling33FlashConfig,
    Ling33FlashTextConfig,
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


@pytest.mark.parametrize("ratio", [None, False, 0, -1, 1.5, 2, 8])
def test_reject_invalid_ratio(ratio):
    with pytest.raises(ValueError, match="index_compress_ratio"):
        make_variant_vlm_config(index_compress_ratio=ratio)


def test_loader_resolution(tmp_path):
    cfg = make_variant_vlm_config(hybrid=True)
    cfg.to_json_file(tmp_path / "config.json", use_diff=False)
    loaded = AutoConfig.from_pretrained(tmp_path, trust_remote_code=True)
    assert isinstance(loaded, Ling33FlashConfig)
    assert loaded.model_type == "ling3_3_flash"
    assert isinstance(loaded.text_config, Ling33FlashTextConfig)
    assert loaded.text_config.model_type == "ling3_3_flash_text"
    assert loaded.text_config.to_dict()["index_k_norm_type"] == "LayerNorm"
    assert get_model(loaded.model_type) is TurboLing33FlashForConditionalGeneration
    assert get_model("bailing_moe_v3_vl") is not TurboLing33FlashForConditionalGeneration


def test_init_context_applies_indexer_overrides_and_strips_disabled_mtp():
    config = make_variant_vlm_config(num_nextn_predict_layers=1)
    overrides = {"indexer_trainable": True, "dsa_indexer_loss_coeff": 0.25}
    engine = EngineConfig(extra={"model_overrides": overrides})
    with TurboLing33FlashForConditionalGeneration.init_context(config, engine):
        assert config.text_config.num_nextn_predict_layers == 0
        assert config.text_config.indexer_trainable
        assert config.text_config.dsa_indexer_loss_coeff == 0.25

    with pytest.raises(ValueError, match="indexer_trainable"):
        config.text_config.apply_csa_overrides({"indexer_trainable": False})


def test_hybrid_flops():
    flops = Ling33FlashFlops(make_variant_vlm_config(hybrid=True), None)
    assert (flops.n_mla, flops.n_kda) == (1, 1)
    assert not flops._layer_is_mla(0) and flops._layer_is_mla(1)
