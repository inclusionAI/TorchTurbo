"""TorchTurbo integration for DeepSeek V4.1 text SFT."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from torch import nn
from transformers import AutoModelForCausalLM

from ...engine.checkpoint.distributed import collective_check, rank_zero_call
from ...engine.config import EngineConfig
from ...engine.metrics.flops import BaseModelFlops
from ...logging import get_logger
from ...parallel import FSDPParallelPlan
from ...runtime import get_device_runtime
from ..base import TurboModel
from ..registry import register_model
from ..weight_converter import BaseWeightConverter
from .configuration_deepseek_v41 import DeepseekV41Config, DeepseekV41TextConfig
from .modeling_deepseek_v41 import DeepseekV41ForCausalLM
from .packed_metadata import PackedAttentionMetadata
from .parallel_plan import get_parallel_plan

if TYPE_CHECKING:
    from ..modules.attention.ulysses import SequenceParallelInputSlicingSpec


logger = get_logger(__name__)

def _validate_sft_config(text: DeepseekV41TextConfig, engine_config: EngineConfig) -> None:
    # TODO: Support MTP/DSpark training, resume and HF export together.
    # Until then, load the backbone only and omit draft weights and ratios.
    if engine_config.mtp.enabled:
        raise NotImplementedError("DeepSeek V4.1 Native training supports the text backbone only.")
    layers = text.num_hidden_layers
    drafts = text.num_nextn_predict_layers
    count = len(text.compress_ratios)
    if count not in (layers, layers + drafts):
        raise ValueError(
            f"compress_ratios has {count} entries for {layers} decoder layers and {drafts} MTP layers. "
            "Expected one entry per decoder layer, optionally followed by one per MTP layer."
        )
    text.validate_sft_settings()
    # TopKRouter normalizes selected sigmoid/sqrtsoftplus scores, but not pre-softmax routing.
    if text.gate_temp != 1.0:
        raise ValueError("DeepSeek V4.1 training requires gate_temp=1.0.")
    if text.num_experts_per_tok > 1 and text.norm_topk_prob != (text.scoring_func != "softmax"):
        raise ValueError(f"Unsupported norm_topk_prob={text.norm_topk_prob} for {text.scoring_func} routing.")
    if text.routed_scaling_factor == 0:
        raise ValueError("DeepSeek V4.1 training requires a nonzero routed_scaling_factor.")
    moe = engine_config.moe
    if (
        moe.aux_loss_coeff
        or moe.z_loss_coeff
        or moe.token_dispatcher != "alltoall"
        or moe.virtual_expert_load_balance
        or moe.mega_moe.enable
    ):
        raise ValueError(
            "DeepSeek V4.1 requires alltoall without MegaMoE, virtual experts, aux loss or z-loss. "
            f"Received {moe}."
        )
    logger.info_rank0(
        "DeepSeek V4.1 train_engram=%s indexer_kl_loss_coeff=%s",
        text.train_engram, text.indexer_kl_loss_coeff,
    )


class DeepseekV41WeightConverter(BaseWeightConverter):
    """Map TorchTurbo expert and router names to the flat HF checkpoint."""

    def __init__(
        self, model: TurboDeepseekV41ForCausalLM, parallel_context: dict[str, Any], model_path: str,
    ) -> None:
        super().__init__(model, parallel_context, model_path)
        # BaseWeightConverter reads expert dimensions directly from self.config.
        self.config = model.config.text_config

    def get_expert_gate_name(self) -> str:
        return "w1"

    def get_expert_up_name(self) -> str:
        return "w3"

    def get_expert_down_name(self) -> str:
        return "w2"

    def get_hf_expert_mlp_name(self) -> str:
        return "ffn"

    def get_hf_gate_bias_name(self) -> str:
        return "gate.bias"


@register_model(
    "deepseek_v41", config_cls=DeepseekV41Config, auto_class=AutoModelForCausalLM
)
class TurboDeepseekV41ForCausalLM(TurboModel, DeepseekV41ForCausalLM):
    @classmethod
    @contextmanager
    def init_context(cls, config: DeepseekV41Config, engine_config: EngineConfig) -> Iterator[None]:
        text = config.text_config
        collective_check(lambda: _validate_sft_config(text, engine_config))

        def check_settings() -> None:
            if text.indexer_kl_loss_coeff != reference_kl:
                raise ValueError("DeepSeek V4.1 requires the same indexer_kl_loss_coeff on all ranks.")
            if text.compress_ratios != reference_ratios:
                raise ValueError("DeepSeek V4.1 requires the same decoder compress_ratios on all ranks.")
            text.validate_attention_layout()
            if text.indexer_kl_loss_coeff:
                raise NotImplementedError("Indexer KL requires the KL training kernels.")

        if engine_config.parallel_plan is not None and engine_config.parallel_plan.sp_size != 1:
            raise NotImplementedError("DeepSeek V4.1 Native training requires SP=1.")
        ac_config = engine_config.activation_checkpointing
        if ac_config.enabled:
            cls._validate_checkpointing(ac_config.use_reentrant)
        with super().init_context(config, engine_config):
            # Compare the decoder layout after the base context disables MTP.
            reference_kl, reference_ratios = rank_zero_call(
                lambda: (text.indexer_kl_loss_coeff, text.compress_ratios)
            )
            collective_check(check_settings)
            config._attn_implementation = "eager"
            state = cls._force_config_dtype_float32(config.text_config)
            try:
                yield
            finally:
                cls._restore_config_dtype(config.text_config, state)

    @classmethod
    def get_default_parallel_plan(cls, **kwargs: Any) -> FSDPParallelPlan:
        return get_parallel_plan()

    def _freeze_fixed_parameters(self) -> None:
        text = self.config.text_config
        super()._freeze_fixed_parameters()
        for layer_id in text.engram_layer_ids:
            self.layers[layer_id].engram.embed.weight.requires_grad_(text.train_engram)

    def on_materialized(self) -> None:
        if self.engram_hash is not None:
            self.engram_hash.build(get_device_runtime().device, model_path=self.name_or_path)
        self._freeze_fixed_parameters()

    def get_weight_converter(
        self, parallel_context: dict[str, Any], model_path: str,
    ) -> DeepseekV41WeightConverter:
        return DeepseekV41WeightConverter(self, parallel_context, model_path)

    def get_lm_head(self) -> nn.Module:
        return self.head

    def get_norm(self) -> nn.Module:
        return self.norm

    def get_flops_class(self) -> type[BaseModelFlops]:
        from .mfu import DeepseekV41Flops

        return DeepseekV41Flops

    def get_sequence_parallel_input_slicing_spec(self) -> SequenceParallelInputSlicingSpec:
        """Keep boundary metadata global and slice aligned token inputs."""
        spec = super().get_sequence_parallel_input_slicing_spec()
        sliced_inputs = (*spec.sliced_inputs, ("inputs_embeds", 1))
        return replace(spec, sliced_inputs=sliced_inputs)

    def on_prepare_inputs(
        self,
        inputs: dict[str, Any],
        *,
        source_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prepared = dict(super().on_prepare_inputs(inputs, source_inputs=source_inputs))
        if prepared.get("position_ids") is None:
            # Direct Engine calls may omit positions. The backend would number the entire row.
            cu = prepared["cu_seq_lens_q"]
            width = prepared["input_ids"].size(1)
            prepared["position_ids"] = PackedAttentionMetadata.from_boundaries(cu, width).position_ids
        return prepared
