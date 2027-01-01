"""Ling 3.3 Flash configuration.

Ling 3.3 Flash is a small architectural variation of Bailing MoE V3 VL: it keeps
the hybrid KDA/MLA backbone and adds a compressed sparse attention (CSA)
indexer to every full-attention (MLA) layer.
"""

from __future__ import annotations

import math
from typing import Any

from transformers import PretrainedConfig

from torchturbo.models.bailing_moe_v3_vl.configuration_bailing_moe_v3_vl import (
    BailingMoeV3Config,
    BailingMoeV3VLConfig,
)

# Release settings that differ from the shared Bailing text configuration.
_TEXT_DEFAULTS = {
    "num_hidden_layers": 72,
    "hidden_size": 4096,
    "intermediate_size": 10240,
    "eos_token_id": 156895,
    "max_position_embeddings": 1048576,
    "num_attention_heads": 64,
    "num_key_value_heads": 64,
    "q_lora_rank": 1536,
    "rope_theta": 20000000.0,
    "partial_rotary_factor": 0.5,
    "rotary_dim": 64,
    "use_mla_nope": False,
    "gated_attention_proj_granularity_type": "head_wise",
    "no_kda_lora": True,
    "kda_safe_gate": True,
    "kda_lower_bound": -5.0,
    "group_norm_size": 1,
    "linear_silu": True,
    "first_k_dense_replace": 4,
    "num_experts": 512,
    "moe_intermediate_size": 1280,
    "moe_shared_expert_intermediate_size": 1280,
    "routed_scaling_factor": 2.5,
    "norm_topk_prob": True,
    "use_attention_residual": False,
    "attention_residual_block_size": 0,
    "attn_res_split_attn_mlp": False,
    "use_power_adaptive_activation": False,
    "power_adaptive_m": 2.5,
    "use_latent_moe": False,
    "latent_moe_scale_factor": 4.0,
    "latent_moe_route_on_latent": False,
}

_CSA_FIELD_NAMES = (
    "index_compress_ratio",
    "index_weighted_pooling",
    "index_topk",
    "index_head_dim",
    "index_n_heads",
    "index_k_norm_type",
    "indexer_k_norm_type",
    "index_k_norm_eps",
    "indexer_rope_interleave",
    "indexer_softmax_scale",
    "index_init_tokens",
    "index_local_tokens",
    "index_skip_topk_offset",
    "index_topk_freq",
    "index_topk_pattern",
    "dsa_indexer_loss_coeff",
    "dsa_global_kl_loss_coeff",
    "indexer_trainable",
)

_LEGACY_BACKEND_FIELDS = ("csa_attention_backend", "csa_indexer_backend")


def _reject_legacy_backends(values: dict[str, Any]) -> None:
    legacy = [name for name in _LEGACY_BACKEND_FIELDS if name in values]
    if legacy:
        raise ValueError(
            f"{', '.join(legacy)} is no longer a model configuration field; "
            "select CSA implementations through engine_config.ops.overrides."
        )


def _extract_csa_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    _reject_legacy_backends(kwargs)
    return {name: kwargs.pop(name) for name in _CSA_FIELD_NAMES if name in kwargs}


def _canonical_k_norm_type(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).lower()
    if normalized in ("rms", "rmsnorm"):
        return "rmsnorm"
    if normalized in ("layer", "layernorm"):
        return "layernorm"
    raise ValueError(
        f"Unsupported index_k_norm_type {value!r}; expected 'rmsnorm' or 'layernorm'."
    )


class Ling33FlashTextConfig(BailingMoeV3Config):
    """Ling 3.3 Flash language configuration with compressed sparse attention."""

    has_no_defaults_at_init = True
    model_type = "ling3_3_flash_text"

    def __init__(
        self,
        *,
        index_compress_ratio: int = 4,
        index_weighted_pooling: bool = True,
        index_topk: int | None = 2048,
        index_head_dim: int | None = 128,
        index_n_heads: int | None = 32,
        index_k_norm_type: str | None = None,
        indexer_k_norm_type: str | None = None,
        index_k_norm_eps: float | None = 1e-6,
        indexer_rope_interleave: bool | None = True,
        indexer_softmax_scale: float | None = None,
        # Phase 1 explicitly rejects these Megatron/SGLang fields instead of
        # silently producing different semantics.
        index_init_tokens: int = 0,
        index_local_tokens: int = 0,
        index_skip_topk_offset: int = 0,
        index_topk_freq: int = 1,
        index_topk_pattern: Any | None = None,
        dsa_indexer_loss_coeff: float = 0.0,
        dsa_global_kl_loss_coeff: float = 0.0,
        indexer_trainable: bool = False,
        **kwargs: Any,
    ) -> None:
        _reject_legacy_backends(kwargs)
        kwargs = {**_TEXT_DEFAULTS, **kwargs}
        if kwargs["num_hidden_layers"] == 72:
            # Seven KDA layers followed by one CSA layer in each group.
            kwargs.setdefault("layer_group_size", ([1] * 7 + [0]) * 9)
            kwargs.setdefault("expert_swiglu_limit_list", [0] * 64 + [10] * 8)
            kwargs.setdefault("share_expert_swiglu_limit_list", [0] * 64 + [10] * 8)
        kwargs.setdefault("mrope_section", [8, 12, 12])
        super().__init__(**kwargs)

        self.index_compress_ratio = index_compress_ratio
        self.index_weighted_pooling = index_weighted_pooling
        self.index_topk = index_topk
        self.index_head_dim = index_head_dim
        self.index_n_heads = index_n_heads

        index_k_norm_type = _canonical_k_norm_type(index_k_norm_type)
        indexer_k_norm_type = _canonical_k_norm_type(indexer_k_norm_type)
        if (
            index_k_norm_type is not None
            and indexer_k_norm_type is not None
            and index_k_norm_type != indexer_k_norm_type
        ):
            raise ValueError(
                "index_k_norm_type and indexer_k_norm_type disagree: "
                f"{index_k_norm_type!r} != {indexer_k_norm_type!r}."
            )
        self.index_k_norm_type = index_k_norm_type or indexer_k_norm_type or "layernorm"
        self.index_k_norm_eps = index_k_norm_eps
        self.indexer_rope_interleave = indexer_rope_interleave
        self.indexer_softmax_scale = indexer_softmax_scale

        self.index_init_tokens = index_init_tokens
        self.index_local_tokens = index_local_tokens
        self.index_skip_topk_offset = index_skip_topk_offset
        self.index_topk_freq = index_topk_freq
        self.index_topk_pattern = index_topk_pattern
        self.dsa_indexer_loss_coeff = dsa_indexer_loss_coeff
        self.dsa_global_kl_loss_coeff = dsa_global_kl_loss_coeff
        self.indexer_trainable = indexer_trainable
        self._validate_csa_phase1()

    @property
    def csa_block_budget(self) -> int:
        return self.index_topk // self.index_compress_ratio

    @property
    def resolved_indexer_rope_interleave(self) -> bool:
        if self.indexer_rope_interleave is not None:
            return self.indexer_rope_interleave
        return bool(getattr(self, "rope_interleave", False))

    def to_dict(self):
        data = super().to_dict()
        data["index_k_norm_type"] = "LayerNorm" if self.index_k_norm_type == "layernorm" else "RMSNorm"
        return data

    def _validate_csa_phase1(self) -> None:
        ratio = self.index_compress_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, int) or ratio < 1:
            raise ValueError(
                f"index_compress_ratio must be a positive integer, got {ratio!r}."
            )
        if ratio != 4:
            raise ValueError("Ling 3.3 Flash requires index_compress_ratio=4")
        if not isinstance(self.index_weighted_pooling, bool):
            raise ValueError("index_weighted_pooling must be a bool.")
        if (
            self.index_topk is None
            or isinstance(self.index_topk, bool)
            or not isinstance(self.index_topk, int)
            or self.index_topk <= 0
        ):
            raise ValueError("index_topk must be a positive integer.")
        if self.index_topk % ratio != 0:
            raise ValueError(
                "index_topk must be divisible by index_compress_ratio."
            )
        if (
            self.index_head_dim is None
            or isinstance(self.index_head_dim, bool)
            or not isinstance(self.index_head_dim, int)
            or self.index_head_dim <= 0
        ):
            raise ValueError("index_head_dim must be a positive integer.")
        if self.index_head_dim != 128:
            # The phase-1 PyTorch reference only validates the SGLang/Megatron
            # wire contract used by production checkpoints.
            raise NotImplementedError(
                "ling3_3_flash CSA only supports index_head_dim=128; "
                f"got {self.index_head_dim}."
            )
        if (
            self.index_n_heads is None
            or isinstance(self.index_n_heads, bool)
            or not isinstance(self.index_n_heads, int)
            or self.index_n_heads <= 0
        ):
            raise ValueError("index_n_heads must be a positive integer.")
        if (
            self.qk_rope_head_dim is None
            or self.qk_rope_head_dim <= 0
            or self.qk_rope_head_dim % 2 != 0
        ):
            raise ValueError(
                "qk_rope_head_dim must be a positive even integer when CSA is enabled."
            )
        if self.qk_rope_head_dim > self.index_head_dim:
            raise ValueError(
                "qk_rope_head_dim must be <= index_head_dim for CSA."
            )
        if self.index_k_norm_type is None:
            raise ValueError(
                "index_k_norm_type must be provided when CSA is enabled."
            )
        if self.index_k_norm_eps is None:
            raise ValueError(
                "index_k_norm_eps must be provided when CSA is enabled."
            )
        if self.index_init_tokens != 0 or self.index_local_tokens != 0:
            raise NotImplementedError(
                "index_init_tokens / index_local_tokens are not supported in "
                "the phase-1 ling3_3_flash reference."
            )
        if self.index_skip_topk_offset != 0:
            raise NotImplementedError(
                "index_skip_topk_offset is not supported in the phase-1 "
                "ling3_3_flash reference."
            )
        if self.index_topk_freq != 1 or self.index_topk_pattern is not None:
            raise NotImplementedError(
                "index_topk_freq / index_topk_pattern are not supported in "
                "the phase-1 ling3_3_flash reference."
            )
        if not isinstance(self.indexer_trainable, bool):
            raise TypeError("indexer_trainable must be a bool.")
        for name in ("dsa_indexer_loss_coeff", "dsa_global_kl_loss_coeff"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite non-negative float.")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(
                    f"{name} must be finite and non-negative, got {value!r}."
                )
        if float(self.dsa_global_kl_loss_coeff) != 0.0:
            raise NotImplementedError(
                "dsa_global_kl_loss_coeff (sampled full-prefix global KL) is not "
                "implemented for Ling 3.3 Flash; keep it 0.0 and use the selected-block "
                "dsa_indexer_loss_coeff."
            )
        indexer_coeff = float(self.dsa_indexer_loss_coeff)
        if self.indexer_trainable and indexer_coeff <= 0.0:
            raise ValueError(
                "indexer_trainable=True requires a positive "
                "dsa_indexer_loss_coeff; the hard TopK path passes no indexer "
                "gradient to the main loss."
            )
        if not self.indexer_trainable and indexer_coeff > 0.0:
            raise ValueError(
                "dsa_indexer_loss_coeff > 0 requires indexer_trainable=True."
            )
        attention_dropout = float(getattr(self, "attention_dropout", 0.0) or 0.0)
        if indexer_coeff > 0.0 and attention_dropout != 0.0:
            raise NotImplementedError(
                "CSA indexer KL training requires attention_dropout=0.0 because "
                "the target distribution is computed from deterministic main "
                f"attention probabilities (got {attention_dropout})."
            )


class Ling33FlashConfig(BailingMoeV3VLConfig):
    """Composite VLM configuration with a Ling 3.3 Flash language config."""

    has_no_defaults_at_init = True
    model_type = "ling3_3_flash"
    sub_configs = {**BailingMoeV3VLConfig.sub_configs, "text_config": Ling33FlashTextConfig}

    def __init__(
        self,
        text_config: BailingMoeV3Config | dict[str, Any] | None = None,
        vision_config: Any | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        llm_config = kwargs.pop("llm_config", None)
        if text_config is None:
            text_config = llm_config

        top_level_csa = _extract_csa_kwargs(kwargs)

        if text_config is None:
            text_config = Ling33FlashTextConfig(**top_level_csa)
        elif isinstance(text_config, dict):
            fields = {**text_config, **top_level_csa}
            required = {
                "index_n_heads", "index_head_dim", "index_topk", "index_compress_ratio",
                "index_weighted_pooling", "index_k_norm_eps", "indexer_rope_interleave",
            }
            if "indexer_k_norm_type" not in fields:
                required.add("index_k_norm_type")
            if missing := required.difference(fields):
                raise ValueError(f"Missing CSA fields {sorted(missing)}")
            text_config = Ling33FlashTextConfig(**fields)
        elif top_level_csa:
            text_config = Ling33FlashTextConfig(
                **{**text_config.to_dict(), **top_level_csa}
            )
        elif not isinstance(text_config, Ling33FlashTextConfig):
            text_config = Ling33FlashTextConfig(**text_config.to_dict())

        if vision_config is None or isinstance(vision_config, dict):
            vision_config = {
                "out_hidden_size": 4608,
                "deepstack_visual_indexes": [],
                "disable_merger_proj": True,
                **(vision_config or {}),
            }
        kwargs.setdefault("architectures", ["TurboLing33FlashForConditionalGeneration"])
        kwargs.setdefault("dtype", "bfloat16")
        kwargs.setdefault("norm_query_embeds", False)
        kwargs.setdefault("video_start_token_id", 157160)
        kwargs.setdefault("video_end_token_id", 157161)
        super().__init__(
            text_config=text_config,
            vision_config=vision_config,
            **kwargs,
        )
        layout = self.text_config.layer_group_size
        if not isinstance(layout, list) or 0 not in layout or any(
            type(flag) is not int or flag not in (0, 1) for flag in layout
        ):
            raise ValueError("Expected layer_group_size with one KDA/CSA flag per layer")


def resolve_ling_config(config: PretrainedConfig) -> PretrainedConfig:
    """Select Ling for official Bailing VL checkpoints with compressed attention."""
    if config.model_type != BailingMoeV3VLConfig.model_type:
        return config
    fields = config.to_dict()
    if fields["text_config"].get("index_compress_ratio") in (None, 1):
        return config

    # Keep the checkpoint's original HF registration for export.
    fields["model_type"] = Ling33FlashConfig.model_type
    fields["text_config"]["model_type"] = Ling33FlashTextConfig.model_type
    fields.pop("architectures", None)
    if auto_map := fields.get("auto_map"):
        auto_map.pop("AutoConfig", None)
        auto_map.pop("AutoModelForCausalLM", None)
    return Ling33FlashConfig.from_dict(fields, attn_implementation=config._attn_implementation)
