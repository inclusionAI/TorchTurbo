"""DeepSeek V4.1 configuration for transformers library.

Nested config following the qwen3_5 pattern: a top-level ``DeepseekV41Config``
holding ``text_config`` and ``vision_config`` sub-configs. Field names match the
released checkpoint's ``config.json`` keys exactly; ``rope_scaling`` is
flattened into the plain attributes used by the modeling code.
"""

import math
import warnings
from os import PathLike
from typing import Any, Self

from transformers import AutoConfig, PretrainedConfig


class DeepseekV41TextConfig(PretrainedConfig):
    r"""Configuration for the DeepSeek V4.1 text backbone.

    The CSA2 fields control cross-layer KV/index sharing: layers in
    ``kv_source_layer_ids`` own a compressor that publishes the shared
    compressed KV for their layer group, layers in ``index_source_layer_ids``
    run the lightning indexer (Full/Reindex modes), and every other
    ``compress_ratios[i] > 0`` layer reuses the published indices (Reuse mode).
    """

    model_type = "deepseek_v41_text"
    keys_to_ignore_at_inference = ["past_key_values"]
    base_config_key = "text_config"

    def __init__(
        self,
        vocab_size=129280,
        hidden_size=5120,
        moe_intermediate_size=2304,
        num_hidden_layers=40,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        hidden_act="silu",
        swiglu_limit=10.0,
        rms_norm_eps=1e-20,
        attention_bias=False,
        attention_dropout=0.0,
        initializer_range=0.02,
        use_cache=False,
        tie_word_embeddings=False,
        max_position_embeddings=1048576,
        rope_theta=10000.0,
        rope_scaling=None,
        n_routed_experts=384,
        n_shared_experts=1,
        num_experts_per_tok=6,
        scoring_func="sqrtsoftplus",
        gate_temp=1.0,
        topk_method="noaux_tc",
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        sliding_window=128,
        compress_ratios=None,
        compress_rope_theta=160000.0,
        kv_source_layer_ids=None,
        index_source_layer_ids=None,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_source_layer_id=-1,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        indexer_kl_loss_coeff=0.0,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        engram_layer_ids=None,
        engram_num_embeddings=None,
        engram_max_ngram_size=4,
        engram_vocab_size=16000000,
        engram_n_heads=8,
        engram_head_dim=256,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=99092,
        train_engram: bool = False,
        num_nextn_predict_layers=0,
        **kwargs,
    ):
        # Flatten the YaRN dict into the plain attributes consumed by the
        # modeling rope tables; must happen before PretrainedConfig.__init__
        # sees the key.
        rope_scaling = rope_scaling or {}
        self.rope_scaling = rope_scaling or None
        rope_factor = rope_scaling.get("factor", 1.0)
        original_max_position_embeddings = rope_scaling.get(
            "original_max_position_embeddings", 0
        )
        beta_fast = rope_scaling.get("beta_fast", 32)
        beta_slow = rope_scaling.get("beta_slow", 1)
        kwargs.pop("engram_host_offload", None)  # Ignore the legacy placement flag in older checkpoints.
        if kwargs.pop("npu_fused_ops", None) is not None:
            warnings.warn(
                "DeepSeek V4.1 text_config.npu_fused_ops is retired. "
                "Use engine_config.ops.policy=native for a Torch-only run.",
                FutureWarning,
                stacklevel=2,
            )

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.q_lora_rank = q_lora_rank
        self.o_lora_rank = o_lora_rank
        self.o_groups = o_groups
        self.hidden_act = hidden_act
        self.swiglu_limit = swiglu_limit
        self.rms_norm_eps = rms_norm_eps
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        self.tie_word_embeddings = tie_word_embeddings
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_factor = rope_factor
        self.original_max_position_embeddings = original_max_position_embeddings
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow

        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.scoring_func = scoring_func
        self.gate_temp = gate_temp
        self.topk_method = topk_method
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor

        self.sliding_window = sliding_window
        self.compress_ratios = [0] * num_hidden_layers if compress_ratios is None else compress_ratios
        self.compress_rope_theta = compress_rope_theta
        self.kv_source_layer_ids = kv_source_layer_ids or []
        self.index_source_layer_ids = index_source_layer_ids or []
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.candidate_source_layer_id = candidate_source_layer_id
        self.candidate_topk_blocks = candidate_topk_blocks
        self.candidate_block_size = candidate_block_size
        self.indexer_kl_loss_coeff = indexer_kl_loss_coeff
        self.train_engram = train_engram
        self.validate_sft_settings()
        self.indexer_kl_loss_coeff = float(indexer_kl_loss_coeff)

        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = hc_eps

        self.engram_layer_ids = engram_layer_ids or []
        self.engram_num_embeddings = engram_num_embeddings or []
        self.engram_max_ngram_size = engram_max_ngram_size
        self.engram_vocab_size = engram_vocab_size
        self.engram_n_heads = engram_n_heads
        self.engram_head_dim = engram_head_dim
        self.engram_pad_token_id = engram_pad_token_id
        self.engram_compressed_vocab_size = engram_compressed_vocab_size

        self.num_nextn_predict_layers = num_nextn_predict_layers

        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)


    def engram_layout(self) -> tuple:
        """Describe the frozen table layout and the inputs to its row mapping."""
        return (
            self.engram_layer_ids, self.engram_num_embeddings, self.engram_head_dim,
            self.engram_max_ngram_size, self.engram_n_heads, self.engram_pad_token_id,
            self.engram_vocab_size, self.engram_compressed_vocab_size, self.vocab_size,
        )

    def validate_attention_layout(self) -> None:
        """Validate shared KV, Indexer keys and candidates for the decoder layers."""
        if len(self.compress_ratios) != self.num_hidden_layers:
            raise ValueError("compress_ratios must contain one ratio per decoder layer.")
        candidate_source = self.candidate_source_layer_id
        if candidate_source >= 0:
            if candidate_source >= self.num_hidden_layers:
                raise ValueError("candidate_source_layer_id must identify an existing decoder layer.")
            if self.compress_ratios[candidate_source] <= 0:
                raise ValueError("candidate_source_layer_id requires a positive compression ratio.")
            if (
                candidate_source not in self.kv_source_layer_ids
                or candidate_source not in self.index_source_layer_ids
            ):
                raise ValueError("candidate_source_layer_id must identify a joint KV and index source.")
        index_layers = set(self.index_source_layer_ids)
        if any(not 0 <= layer < self.num_hidden_layers for layer in index_layers):
            raise ValueError("index_source_layer_ids must identify existing decoder layers.")
        kv_ratio = topk_ratio = None
        has_index_key = False
        for layer, ratio in enumerate(self.compress_ratios):
            indexes = layer in index_layers
            if indexes and 0 <= candidate_source < layer and ratio > 0:
                candidate_ratio = self.compress_ratios[candidate_source]
                if ratio != candidate_ratio:
                    raise ValueError(
                        f"Layer {layer} cannot reuse candidates from ratio {candidate_ratio} at ratio {ratio}."
                    )
            if layer in self.kv_source_layer_ids:
                kv_ratio = ratio
                has_index_key = indexes
                if indexes:
                    topk_ratio = ratio
                elif topk_ratio is not None and ratio != topk_ratio:
                    raise ValueError(
                        f"KV source layer {layer} cannot reuse top-k from ratio {topk_ratio} at ratio {ratio}."
                    )
            elif ratio > 0 and ratio != kv_ratio:
                raise ValueError(f"Layer {layer} requires a preceding KV source with ratio {ratio}.")
            if indexes and (ratio <= 0 or not has_index_key):
                raise ValueError(f"Indexer layer {layer} requires an Indexer key source with ratio {ratio}.")

    def validate_sft_settings(self) -> None:
        if not isinstance(self.train_engram, bool):
            raise ValueError("train_engram must be a boolean.")
        if self.train_engram:
            raise ValueError("DeepSeek V4.1 Engram tables are frozen in this training path.")
        coeff = self.indexer_kl_loss_coeff
        if (
            isinstance(coeff, bool) or not isinstance(coeff, (int, float))
            or not math.isfinite(coeff) or coeff < 0
        ):
            raise ValueError("indexer_kl_loss_coeff must be finite and non-negative.")


class DeepseekV41VisionConfig(PretrainedConfig):
    """Configuration for the DeepSeek ViT vision tower and aligner."""

    model_type = "deepseek_v41_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        num_hidden_layers=32,
        hidden_size=1024,
        num_attention_heads=16,
        intermediate_size=2816,
        patch_size=14,
        rope_theta=10000.0,
        downsample_ratio=3,
        **kwargs,
    ):
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.patch_size = patch_size
        self.rope_theta = rope_theta
        self.downsample_ratio = downsample_ratio
        super().__init__(**kwargs)


class DeepseekV41Config(PretrainedConfig):
    r"""Top-level configuration for DeepSeek V4.1 (multimodal).

    Holds the nested ``text_config`` / ``vision_config`` sub-configs and the
    multimodal token ids. ``num_nextn_predict_layers`` is delegated to the
    text config so the engine's MTP stripping logic sees it.
    """

    model_type = "deepseek_v41"
    sub_configs = {
        "text_config": DeepseekV41TextConfig,
        "vision_config": DeepseekV41VisionConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        text_config: DeepseekV41TextConfig | dict[str, Any] | None = None,
        vision_config: DeepseekV41VisionConfig | dict[str, Any] | None = None,
        image_token_id: int = 129264,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        if isinstance(vision_config, dict):
            self.vision_config = self.sub_configs["vision_config"](**vision_config)
        elif vision_config is None:
            self.vision_config = self.sub_configs["vision_config"](num_hidden_layers=0)
        else:
            self.vision_config = vision_config

        if isinstance(text_config, dict):
            self.text_config = self.sub_configs["text_config"](**text_config)
        elif text_config is None:
            self.text_config = self.sub_configs["text_config"]()
        else:
            self.text_config = text_config

        self.image_token_id = image_token_id
        self.tie_word_embeddings = tie_word_embeddings
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | PathLike[str], **kwargs: Any,
    ) -> Self | tuple[Self, dict[str, Any]]:
        # Match AutoConfig when loading this class directly. Engram needs the source tokenizer.
        kwargs.setdefault("name_or_path", str(pretrained_model_name_or_path))
        return super().from_pretrained(pretrained_model_name_or_path, **kwargs)

    @property
    def vision_enabled(self) -> bool:
        return self.vision_config.num_hidden_layers > 0

    @property
    def use_cache(self) -> bool:
        return self.text_config.use_cache

    @use_cache.setter
    def use_cache(self, value: bool) -> None:
        self.text_config.use_cache = value

    @property
    def num_nextn_predict_layers(self) -> int:
        return self.text_config.num_nextn_predict_layers

    @num_nextn_predict_layers.setter
    def num_nextn_predict_layers(self, value: int) -> None:
        text = self.text_config
        if value == 0 and self._has_mtp_ratios(text.compress_ratios, text.num_nextn_predict_layers):
            text.compress_ratios = text.compress_ratios[:text.num_hidden_layers]
        text.num_nextn_predict_layers = value

    def _has_mtp_ratios(self, ratios: list[int] | None, drafts: int) -> bool:
        # Some checkpoints already store only the decoder ratios.
        return (
            isinstance(drafts, int) and drafts > 0
            and isinstance(ratios, list)
            and len(ratios) == self.text_config.num_hidden_layers + drafts
        )

    def sync_mtp_export_fields(self, source: dict[str, Any]) -> None:
        """Remove a draft suffix only if the source decoder ratios match training."""
        text = self.text_config
        ratios = source.get("compress_ratios")
        if (
            text.num_nextn_predict_layers == 0
            and self._has_mtp_ratios(ratios, source.get("num_nextn_predict_layers", 0))
            and ratios[:text.num_hidden_layers] == text.compress_ratios
        ):
            source["compress_ratios"] = text.compress_ratios


AutoConfig.register("deepseek_v41", DeepseekV41Config, exist_ok=True)
AutoConfig.register("deepseek_v41_text", DeepseekV41TextConfig, exist_ok=True)
