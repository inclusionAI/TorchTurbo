"""Unit tests for Qwen4 MoE (``model_type="qwen4_moe"``) registration and config."""

from __future__ import annotations

import json

import pytest
import torch
from transformers import AutoConfig, AutoModelForImageTextToText

import torchturbo.models  # noqa: F401
from torchturbo.models.qwen4_exp.mfu import Qwen4ExpFlops
from torchturbo.models.qwen4_moe import (
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
    TurboQwen4MoeForConditionalGeneration,
)
from torchturbo.models.registry import get_model


def _tiny_qwen4_moe_config_dict() -> dict:
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 256,
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "hc_count": 4,
            "hc_lowrank": 32,
            "ple_layer_ids": [2],
            "ple_embed_dim": 128,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 64,
            "make_ngram_vocab_size_divisible_by": 16,
            "split_ngram_parts": 4,
            "eos_token_id": 2,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 32,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "output_gate_type": "sigmoid",
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [3, 3, 2],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
        },
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": 128,
            "num_position_embeddings": 16,
        },
    }


def test_qwen4_moe_registered_in_turbo_and_transformers():
    assert get_model("qwen4_moe") is TurboQwen4MoeForConditionalGeneration
    cfg = AutoConfig.for_model("qwen4_moe")
    assert isinstance(cfg, Qwen4MoeConfig)
    assert isinstance(cfg.text_config, Qwen4MoeTextConfig)
    assert isinstance(cfg.vision_config, Qwen4MoeVisionConfig)
    assert AutoModelForImageTextToText._model_mapping[Qwen4MoeConfig] is (
        TurboQwen4MoeForConditionalGeneration
    )


def test_qwen4_moe_meta_instantiation_and_ple_sharding():
    cfg = Qwen4MoeConfig(**_tiny_qwen4_moe_config_dict())
    assert cfg.model_type == "qwen4_moe"
    assert cfg.text_config.model_type == "qwen4_moe_text"
    assert cfg.vision_config.model_type == "qwen4_moe_vision"
    assert cfg.text_config.ple_layer_ids == [2]
    assert cfg.text_config.split_ngram_parts == 4

    with torch.device("meta"):
        model = TurboQwen4MoeForConditionalGeneration(cfg)

    assert model.get_flops_class() is Qwen4ExpFlops
    assert model.model.language_model.layers[1].ple is not None
    assert model.model.language_model.layers[0].ple is None
    plan = model.get_default_parallel_plan()
    assert "model.language_model.layers.*.mlp" in plan.plan


def test_qwen4_moe_swift_registration():
    pytest.importorskip("swift")
    from swift.model import MODEL_MAPPING

    from torchturbo.adapters.msswift import MSSwiftAdapter
    from torchturbo.models.qwen4_moe.swift_loader import Qwen4MoeLoader
    from torchturbo.models.qwen4_moe.swift_template import TEMPLATE_TYPE

    adapter = MSSwiftAdapter()
    adapter.activate()
    try:
        meta = MODEL_MAPPING["turbo_qwen4_moe"]
        assert meta.template == TEMPLATE_TYPE
        assert meta.candidate_templates == [TEMPLATE_TYPE]
        assert issubclass(meta.loader, Qwen4MoeLoader)
        assert "tiktoken" in meta.requires
        assert meta.is_multimodal is True
    finally:
        adapter.deactivate()


def test_qwen4_moe_export_records_absent_mtp(tmp_path):
    from torchturbo.engine.backends.fsdp2.checkpoint.weight_saver import (
        _sync_mtp_layer_count,
    )
    from torchturbo.engine.config import EngineConfig, MTPConfig

    source = _tiny_qwen4_moe_config_dict()
    source["text_config"].update(mtp_num_hidden_layers=1, mtp={"num_hidden_layers": 1})
    config = Qwen4MoeConfig(**source)
    with (
        pytest.raises(ValueError, match="MTP training is not supported"),
        TurboQwen4MoeForConditionalGeneration.init_context(
            config, EngineConfig(mtp=MTPConfig(enabled=True)),
        ),
    ):
        pass

    with TurboQwen4MoeForConditionalGeneration.init_context(config, EngineConfig()):
        runtime_config = config.to_dict()
    exported = tmp_path / "config.json"
    exported.write_text(json.dumps(source))
    _sync_mtp_layer_count(exported, runtime_config)
    text_config = json.loads(exported.read_text())["text_config"]
    assert text_config["mtp_num_hidden_layers"] == 0
    assert text_config["mtp"]["num_hidden_layers"] == 0


def test_qwen4_optional_xgrammar_is_scoped_to_the_tokenizer(tmp_path):
    pytest.importorskip("swift")
    from transformers import dynamic_module_utils

    from torchturbo.models.qwen4_moe.swift_loader import _allow_optional_xgrammar

    optional_import = (
        "import tiktoken\n"
        "class Qwen4Tokenizer:\n"
        "    def init_xgrammar(self):\n"
        "        from xgrammar import TokenizerInfo\n"
    )
    tokenizer = tmp_path / "tokenization_qwen4.py"
    tokenizer.write_text(optional_import)
    unrelated = tmp_path / "other.py"
    unrelated.write_text(optional_import)
    original = dynamic_module_utils.get_imports
    with _allow_optional_xgrammar(tmp_path):
        assert dynamic_module_utils.get_imports(tokenizer) == ["tiktoken"]
        assert "xgrammar" in dynamic_module_utils.get_imports(unrelated)
        tokenizer.write_text("import xgrammar\n" + optional_import)
        assert "xgrammar" in dynamic_module_utils.get_imports(tokenizer)
    assert dynamic_module_utils.get_imports is original
