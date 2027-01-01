"""Shared tiny Ling 3.3 Flash configurations for CSA tests."""

from __future__ import annotations

from torchturbo.models.ling3_3_flash.configuration_ling3_3_flash import (
    Ling33FlashConfig,
    Ling33FlashTextConfig,
)

_TEXT_CONFIG = {
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_hidden_layers": 2,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "head_dim": 8,
    "qk_nope_head_dim": 4,
    "qk_rope_head_dim": 8,
    "v_head_dim": 8,
    "kv_lora_rank": 8,
    "q_lora_rank": None,
    "gated_attention_proj_granularity_type": None,
    "no_kda_lora": False,
    "routed_scaling_factor": 1.0,
    "rope_theta": 600000.0,
    "rotary_dim": 8,
    "mrope_section": [2, 1, 1],
    "num_experts": 4,
    "num_shared_experts": 1,
    "moe_intermediate_size": 8,
    "moe_shared_expert_intermediate_size": 8,
    "num_experts_per_tok": 2,
    "n_group": 1,
    "topk_group": 1,
    "layer_group_size": [0, 0],
    "first_k_dense_replace": 1,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "use_cache": False,
    "expert_swiglu_limit_list": [0.0, 4.0, 4.0],
    "share_expert_swiglu_limit_list": [0.0, 5.0, 5.0],
    "num_nextn_predict_layers": 0,
    "index_compress_ratio": 4,
    "index_weighted_pooling": False,
    "indexer_rope_interleave": None,
    "index_topk": 8,
    "index_head_dim": 128,
    "index_n_heads": 2,
    "index_k_norm_type": "rmsnorm",
    "index_k_norm_eps": 1e-6,
    "indexer_trainable": False,
}

_VISION_CONFIG = {
    "depth": 1,
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_heads": 2,
    "patch_size": 2,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "num_position_embeddings": 16,
    "disable_merger_proj": True,
    "deepstack_visual_indexes": [],
}


def make_text_config(**overrides) -> Ling33FlashTextConfig:
    config = Ling33FlashTextConfig(**{**_TEXT_CONFIG, **overrides})
    config._attn_implementation = "eager"
    return config


CONFIG_VARIANTS: dict[str, dict] = {
    "base": {},
    "q_lora": {"q_lora_rank": 8},
    "head_wise_gate": {"gated_attention_proj_granularity_type": "head_wise"},
    "non_interleave": {"rope_interleave": False},
    "layernorm_index": {"index_k_norm_type": "layernorm"},
    # Mirrors the production Ling 3.3 Flash layout: low-rank Q projection, head-wise
    # attention gate and LayerNorm indexer keys.
    "realistic": {
        "q_lora_rank": 8,
        "gated_attention_proj_granularity_type": "head_wise",
        "index_k_norm_type": "layernorm",
    },
}


def make_variant_text_config(variant: str = "realistic", **overrides) -> Ling33FlashTextConfig:
    merged = {**CONFIG_VARIANTS[variant], **overrides}
    return make_text_config(**merged)


def make_vlm_config(*, hybrid: bool = False, attention: str = "eager", **overrides):
    text_overrides = dict(overrides)
    if hybrid:
        text_overrides["layer_group_size"] = [1, 0]
        # The AscendC KDA training op requires the in-kernel safe gate.
        text_overrides.setdefault("kda_safe_gate", True)
    config = Ling33FlashConfig(
        text_config=make_text_config(**text_overrides),
        vision_config=_VISION_CONFIG,
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
        mrope_section=[2, 1, 1],
    )
    config._attn_implementation = attention
    config.text_config._attn_implementation = attention
    return config


def make_variant_vlm_config(
    variant: str = "realistic",
    *,
    hybrid: bool = False,
    attention: str = "eager",
    **overrides,
):
    return make_vlm_config(
        hybrid=hybrid,
        attention=attention,
        **{**CONFIG_VARIANTS[variant], **overrides},
    )
