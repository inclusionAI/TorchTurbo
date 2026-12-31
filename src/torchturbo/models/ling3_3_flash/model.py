"""TorchTurbo training and packed attention for Ling 3.3 Flash."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from functools import partial, wraps
from types import MethodType
from typing import Any

import torch
from torch import nn

from torchturbo.engine.config import EngineConfig, ParameterGroup
from torchturbo.parallel import FSDPParallelPlan
from torchturbo.runtime import get_device_runtime

from ..bailing_hybrid.attention import patch_kda_forward, patch_rms_norm
from ..bailing_moe_v3_vl import modeling_bailing_moe_v3_vl as packed
from ..bailing_moe_v3_vl.model import BailingVLWeightConverter
from ..base import TurboVLMModel
from ..modules.attention.ulysses import SequenceParallelInputSlicingSpec
from ..registry import register_model
from .configuration_ling3_3_flash import Ling33FlashConfig
from .csa import Ling33FlashMultiLatentAttention, csa_forward, pack_attention_mask
from .modeling_bailing_moe_v3_3 import (
    BailingMoeV3DecoderLayer,
    BailingMoeV3KimiDeltaAttention,
    BailingMoeV3RMSNorm,
    BailingMoeV3VLForConditionalGeneration,
    BailingMoeV3VLModel,
)


class Ling33FlashDecoderLayer(BailingMoeV3DecoderLayer):
    mla_cls = Ling33FlashMultiLatentAttention


class Ling33FlashVLModel(BailingMoeV3VLModel):
    """Use the packed VL input path and slice only after vision embedding fusion."""

    decoder_layer_cls = Ling33FlashDecoderLayer
    vision_cls = packed.BailingMoeV3VLVisionModel
    _mtp_detach_heads = False
    _supports_attention_backend = True
    _supports_flash_attn = True
    _supports_flash_attn_2 = True
    _supports_sdpa = True

    # These helpers share the packed segment layout used by the VL forward.
    get_vision_position_ids = packed.BailingMoeV3VLModel.get_vision_position_ids
    get_rope_index = packed.BailingMoeV3VLModel.get_rope_index
    compute_3d_position_ids = packed.BailingMoeV3VLModel.compute_3d_position_ids
    get_image_features = packed.BailingMoeV3VLModel.get_image_features
    get_video_features = packed.BailingMoeV3VLModel.get_video_features
    get_placeholder_mask = packed.BailingMoeV3VLModel.get_placeholder_mask

    @wraps(packed.BailingMoeV3VLModel.forward)
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> packed.BailingMoeV3VLModelOutputWithPast:
        # The shared VL forward consumes attention_mask when computing positions.
        if attention_mask is not None and kwargs.get("cu_seq_lens_q") is None:
            kwargs["text_attention_mask"] = attention_mask
        return packed.BailingMoeV3VLModel.forward(self, input_ids, attention_mask, *args, **kwargs)

    def _forward_text(self, **kwargs: Any) -> packed.MoeV3ModelOutputWithPast:
        attention_mask = kwargs.pop("text_attention_mask", None)
        if attention_mask is None:
            return packed.BailingMoeV3Model.forward(self, **kwargs)

        # Pack once after media fusion so KDA and CSA use identical sample boundaries.
        inputs_embeds = kwargs["inputs_embeds"]
        if attention_mask.shape != (1, inputs_embeds.size(1)):
            raise ValueError(
                "Ling expects attention_mask [1, sequence_length] or global cu_seq_lens_q for SP."
            )
        cu_seq_lens, order = pack_attention_mask(attention_mask[0].to(inputs_embeds.device))
        kwargs["cu_seq_lens_q"] = cu_seq_lens
        kwargs["inputs_embeds"] = inputs_embeds.index_select(1, order)
        for name in ("position_ids", "text_position_ids"):
            kwargs[name] = kwargs[name].index_select(-1, order)
        outputs = packed.BailingMoeV3Model.forward(self, **kwargs)

        restore = order.argsort()
        outputs.last_hidden_state = outputs.last_hidden_state.index_select(1, restore)
        if outputs.hidden_states is not None:
            outputs.hidden_states = tuple(
                state.index_select(1, restore) for state in outputs.hidden_states
            )
        if outputs.attentions is not None:
            outputs.attentions = tuple(
                weights.index_select(-2, restore).index_select(-1, restore)
                if weights is not None else None
                for weights in outputs.attentions
            )
        if outputs.router_logits is not None:
            outputs.router_logits = tuple(
                tuple(value.index_select(1, restore) for value in layer)
                for layer in outputs.router_logits
            )
        return outputs


@register_model("ling3_3_flash", config_cls=Ling33FlashConfig)
class TurboLing33FlashForConditionalGeneration(
    TurboVLMModel, BailingMoeV3VLForConditionalGeneration
):
    """Train the standard Ling 3.3 Flash model with packed CSA and KDA."""

    config_class = Ling33FlashConfig
    model_cls = Ling33FlashVLModel
    vision_tower_module_names = ("model.visual",)
    multi_modal_projector_module_names = ("linear_proj",)
    mtp_module_names = ()
    _supports_attention_backend = True
    _supports_flash_attn = True
    _supports_flash_attn_2 = True
    _supports_sdpa = True

    def __init__(self, config: Ling33FlashConfig) -> None:
        if config.text_config.num_nextn_predict_layers:
            raise NotImplementedError("ling3_3_flash CSA is not supported with MTP layers.")
        super().__init__(config)
        self._configure_indexer_gradients()

    def _configure_indexer_gradients(self) -> None:
        text_config = self.config.text_config
        for i in text_config.full_attention_layer_ids:
            self.model.layers[i].attention.indexer.requires_grad_(text_config.indexer_trainable)

    @classmethod
    @contextmanager
    def init_context(
        cls, config: Ling33FlashConfig, engine_config: EngineConfig
    ) -> Iterator[None]:
        text_config = config.text_config
        if not engine_config.mtp.enabled:
            text_config.num_nextn_predict_layers = 0
        if text_config.indexer_trainable and engine_config.checkpoint.lora_export_mode == "adapter":
            raise ValueError("Trainable Indexer requires lora_export_mode=merged")
        with super().init_context(config, engine_config):
            yield

    def get_flops_class(self):
        from .mfu import Ling33FlashFlops

        return Ling33FlashFlops

    def get_weight_converter(
        self, parallel_context: dict[str, Any], model_path: str
    ) -> BailingVLWeightConverter:
        return BailingVLWeightConverter(self, parallel_context, model_path)

    @classmethod
    def get_default_parallel_plan(cls) -> FSDPParallelPlan:
        from ..bailing_moe_v3_vl.parallel_plan import get_parallel_plan

        return get_parallel_plan()

    def get_optimizer_recipe(self, optimizer_name: str):
        if optimizer_name == "muon":
            from .optimizer_recipe import get_muon_recipe

            return get_muon_recipe(self)
        return super().get_optimizer_recipe(optimizer_name)

    def get_parameter_groups(
        self,
    ) -> dict[ParameterGroup, Iterable[tuple[str, nn.Parameter]]]:
        groups = super().get_parameter_groups()
        groups[ParameterGroup.LANGUAGE_MODEL] = (
            (name, parameter)
            for name, parameter in self.named_parameters()
            if name.startswith("lm_head.")
            or (name.startswith("model.") and not name.startswith("model.visual."))
        )
        return groups

    def prepare_peft_config(self, peft_config: Any) -> None:
        """Keep Indexer projections outside the adapter, including all-linear."""
        excluded = peft_config.exclude_modules
        if isinstance(excluded, str):
            peft_config.exclude_modules = rf"(?:{excluded})|(?:.*\.attention\.indexer\..*)"
        else:
            names = {name for name, _ in self.named_modules() if ".attention.indexer." in name}
            peft_config.exclude_modules = set(excluded or ()) | names

    def on_peft_applied(self) -> None:
        """Restore full-rank Indexer gradients after PEFT freezes the base model."""
        self._configure_indexer_gradients()

    def get_sequence_parallel_input_slicing_spec(self) -> SequenceParallelInputSlicingSpec:
        return SequenceParallelInputSlicingSpec(
            self.model,
            Ling33FlashVLModel._forward_text,
            forward_name="_forward_text",
            sliced_inputs=(
                ("inputs_embeds", 1),
                ("position_ids", -1),
                ("text_position_ids", -1),
                ("mtp_shifted_input_ids", 1),
            ),
        )

    def on_parallelized(self, parallel_context: dict[str, Any]) -> None:
        sp_info = parallel_context["sp"]
        sp_group = sp_info["sp_group"]
        sp_size = sp_info["sp_size"]
        sp_rank = sp_info["sp_rank"]
        if self.config.text_config.num_attention_heads % sp_size:
            raise ValueError("Ling 3.3 Flash attention heads must be divisible by sp_size.")

        patch_rms_norm(BailingMoeV3RMSNorm)
        patch_kda_forward(BailingMoeV3KimiDeltaAttention, sp_group, sp_size, sp_rank)
        bound_forward = partial(csa_forward, sp_group=sp_group, sp_size=sp_size, sp_rank=sp_rank)
        for layer in self.model.layers:
            if isinstance(layer.attention, Ling33FlashMultiLatentAttention):
                layer.attention.forward = MethodType(bound_forward, layer.attention)

    def on_materialized(self) -> None:
        device = get_device_runtime().device
        self.model.rotary_emb._ensure_inv_freq_initialized(device)
        visual_rotary = self.model.visual.rotary_pos_emb
        head_dim = self.config.vision_config.hidden_size // self.config.vision_config.num_heads
        with torch.device(device):
            initialized = packed.Qwen3VLMoeVisionRotaryEmbedding(head_dim // 2)
        visual_rotary.register_buffer("inv_freq", initialized.inv_freq, persistent=False)
