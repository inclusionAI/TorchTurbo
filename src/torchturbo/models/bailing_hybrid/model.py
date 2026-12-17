from types import MethodType

from typing_extensions import override

from transformers import AutoModelForCausalLM

from torchturbo.engine.optimizers import OptimizerRecipe
from torchturbo.runtime import get_device_runtime

from ..modules.attention.ulysses import SequenceParallelInputSlicingSpec
from ..modules.mtp import MTPLinearHead
from .mtp import decoder_forward, lm_forward
from ..registry import register_model
from ..base import TurboModel
from ..weight_converter import BaseWeightConverter
from .configuration_bailing_moe_v3 import BailingMoeV3Config
from .modeling_bailing_moe_v3 import BailingMoeV3ForCausalLM

class BailingV3WeightConverter(BaseWeightConverter):
    @override
    def get_hf_gate_bias_name(self):
        return "gate.expert_bias"

    @override
    def validate_hf_export(
        self, source_weight_map: dict[str, str], exported_weight_map: dict[str, str]
    ) -> None:
        """Check MTP coverage for Bailing text and VL checkpoints."""
        start = self.config.num_hidden_layers
        expected_by_layer = {
            f"model.layers.{layer}.": set()
            for layer in range(start, start + self.config.num_nextn_predict_layers)
        }
        if not expected_by_layer:
            return
        for name in source_weight_map:
            parts = name.split(".", 3)
            if len(parts) < 4:
                continue
            prefix = ".".join(parts[:3]) + "."
            if prefix in expected_by_layer:
                expected_by_layer[prefix].add(name)

        for prefix, expected in expected_by_layer.items():
            if not expected:
                raise RuntimeError(f"Source checkpoint index is missing MTP layer {prefix}")
            missing = expected - exported_weight_map.keys()
            if missing:
                raise RuntimeError(f"HF export is missing MTP weights: {sorted(missing)[:20]}")


@register_model(
    "bailing_hybrid", config_cls=BailingMoeV3Config, auto_class=AutoModelForCausalLM
)
class TurboBailingMoeV3ForCausalLM(TurboModel, BailingMoeV3ForCausalLM):
    config_class = BailingMoeV3Config
    base_model_prefix = "model"

    @override
    def should_detach_mtp_head(self) -> bool:
        return self.config.mtp_detach_from_backbone

    @override
    def get_weight_converter(self, parallel_context, model_path):
        return BailingV3WeightConverter(self, parallel_context, model_path)

    @override
    def get_optimizer_recipe(self, optimizer_name: str) -> OptimizerRecipe:
        if optimizer_name == "muon":
            from .optimizer_recipe import get_muon_recipe

            return get_muon_recipe(self)
        return super().get_optimizer_recipe(optimizer_name)

    @override
    def get_sequence_parallel_input_slicing_spec(self) -> SequenceParallelInputSlicingSpec:
        if not self.num_nextn_predict_layers:
            return super().get_sequence_parallel_input_slicing_spec()
        # The LM prepares shifts on the global sequence before entering the decoder.
        return SequenceParallelInputSlicingSpec(
            self.model,
            decoder_forward,
            sliced_inputs=(("input_ids", 1), ("position_ids", -1), ("mtp_shifted_input_ids", 1)),
        )

    def get_flops_class(self):
        """Bailing v3 flops recipe (hybrid MLA+KDA attention, dense+MoE FFN, MTP)."""
        from .mfu import BailingMoeV3Flops

        return BailingMoeV3Flops

    def __init__(self, config: BailingMoeV3Config) -> None:
        # Checkpoint-provided configs may predate gradient isolation.
        config.mtp_detach_from_backbone = getattr(config, "mtp_detach_from_backbone", False)
        self._pre_init_patches(config)
        super().__init__(config)
        if self.num_nextn_predict_layers:
            self.model.forward = MethodType(decoder_forward, self.model)
            self.forward = MethodType(lm_forward, self)
            # Preserve the initialized parameter, including tied embeddings.
            self.lm_head.__class__ = MTPLinearHead

    @classmethod
    def get_default_parallel_plan(cls, **kwargs):
        from .parallel_plan import get_parallel_plan

        return get_parallel_plan(**kwargs)

    def on_parallelized(self, parallel_context):
        sp_info = parallel_context["sp"]
        sp_group = sp_info["sp_group"]
        sp_size = sp_info["sp_size"]
        sp_rank = sp_info["sp_rank"]
        assert sp_size >= 1, "must be"

        if self.config._attn_implementation != "flash_attention_2":
            raise NotImplementedError(
                "BailingMoeV3 sequence parallelism requires flash_attention_2 "
                "for MLA layers. Pass `--flash_attn fa2` to enable it."
            )

        # MLA layers dispatch through the registered turbo_ulysses interface;
        # KDA layers rewrite their forward instead.
        self.register_sp_attention_interface(sp_info)
        self.patch_kda_forward(sp_group, sp_size, sp_rank)

    @classmethod
    def patch_kda_forward(cls, sp_group, sp_size, sp_rank):
        from .attention import patch_kda_forward as install_kda_forward
        from .modeling_bailing_moe_v3 import BailingMoeV3KimiDeltaAttention

        install_kda_forward(BailingMoeV3KimiDeltaAttention, sp_group, sp_size, sp_rank)

    @staticmethod
    def _pre_init_patches(config):
        from . import modeling_bailing_moe_v3 as bailing_moe_v3_model
        from torchturbo.ops import ops

        def rms_norm_forward(self, hidden_states):
            return ops.rms_norm(hidden_states, self.weight, self.variance_epsilon)

        bailing_moe_v3_model.BailingMoeV3RMSNorm.forward = rms_norm_forward

    def on_materialized(self):
        """Initialize runtime buffers after weights are on the real device."""

        device = get_device_runtime().device
        rotary_emb = self.model.rotary_emb
        inv_freq, rotary_emb.attention_scaling = rotary_emb.rope_init_fn(
            rotary_emb.config, device
        )
        rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)
        rotary_emb.original_inv_freq = inv_freq
