# coding=utf-8
# Copyright 2025 Antgroup and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Bailing Hybrid integration with packed MTP forwards adapted from modeling_bailing_moe_v3."""

from functools import partial
from types import MethodType

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_attn_mask_utils import (
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from typing_extensions import override

from torchturbo.engine.optimizers import OptimizerRecipe
from torchturbo.runtime import get_device_runtime
from torchturbo.utils.flash_attn_utils import cu_seqlens_to_segment_ids

from ..base import TurboModel
from ..modules.attention.ulysses import SequencePadding, SequenceParallelInputSlicingSpec
from ..registry import register_model
from ..weight_converter import BaseWeightConverter
from .configuration_bailing_moe_v3 import BailingMoeV3Config
from .modeling_bailing_moe_v3 import (
    BailingMoeV3ForCausalLM,
    MoEV3CausalLMOutputWithPast,
    MoeV3ModelOutputWithPast,
    logger,
)


def _shift_mtp_inputs(
    input_ids: torch.Tensor,
    cu_seq_lens: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    num_layers: int,
) -> tuple[torch.Tensor, ...]:
    """Shift each sample independently, retaining Hybrid's zero tail fill."""
    length = input_ids.size(-1)
    if cu_seq_lens is not None:
        segments = cu_seqlens_to_segment_ids(cu_seq_lens, length).to(input_ids.device)
    elif attention_mask is not None and attention_mask.ndim == 2:
        # SP padding extends IDs but leaves the original mask intact.
        segments = attention_mask.to(input_ids.device)
        if segments.size(-1) < length:
            segments = F.pad(segments, (0, length - segments.size(-1)))
        else:
            segments = segments[:, -length:]
    else:
        segments = torch.ones_like(input_ids)
    shifted_ids = []
    for offset in range(1, num_layers + 1):
        shifted = torch.zeros_like(input_ids)
        if offset < length:
            same_segment = segments[:, :-offset].eq(segments[:, offset:])
            same_segment &= segments[:, :-offset].ne(0)
            shifted[:, :-offset] = torch.where(
                same_segment, input_ids[:, offset:], 0
            )
        shifted_ids.append(shifted)
    return tuple(shifted_ids)


def _mtp_decoder_forward(
    self,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    past_key_values: Cache | None = None,
    inputs_embeds: torch.Tensor | None = None,
    cache_position: torch.Tensor | None = None,
    use_cache: bool | None = None,
    output_attentions: bool | None = None,
    output_hidden_states: bool | None = None,
    output_router_logits: bool | None = None,
    return_dict: bool | None = None,
    mtp_shifted_input_ids: tuple[torch.Tensor, ...] | None = None,
    **kwargs,
) -> MoeV3ModelOutputWithPast | tuple:
    """Prepare full-sequence MTP inputs and positions before SP slicing."""
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Specify exactly one of input_ids and inputs_embeds")
    source = input_ids if input_ids is not None else inputs_embeds
    cu = kwargs.get("cu_seq_lens_q")
    if mtp_shifted_input_ids is None:
        if input_ids is None:
            raise ValueError("MTP requires input_ids or precomputed mtp_shifted_input_ids")
        mtp_shifted_input_ids = _shift_mtp_inputs(
            input_ids, cu, attention_mask, self.num_nextn_predict_layers
        )
    elif len(mtp_shifted_input_ids) != self.num_nextn_predict_layers:
        raise ValueError("Expected one shifted input per MTP layer")
    elif any(ids.shape != source.shape[:2] for ids in mtp_shifted_input_ids):
        raise ValueError("Shifted MTP IDs must match the padded global batch and sequence length")

    use_cache = use_cache if use_cache is not None else self.config.use_cache
    if self.gradient_checkpointing and self.training and use_cache:
        logger.warning_once("Disabling use_cache during gradient checkpointing.")
        use_cache = False

    if cache_position is None and (position_ids is None or use_cache or past_key_values is not None):
        past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        length = source.size(1)
        cache_position = torch.arange(past_length, past_length + length, device=source.device)
        if position_ids is None and cu is not None and past_key_values is None:
            # Segment IDs are one-based. The zero segment is the SP padding tail.
            segments = cu_seqlens_to_segment_ids(cu, length)
            starts = cu[(segments - 1).clamp_min(0)]
            position_ids = (cache_position - starts.to(source.device)).masked_fill(
                segments.to(source.device) == 0, 0
            )
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    return self._forward_text(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        cache_position=cache_position,
        mtp_shifted_input_ids=mtp_shifted_input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        output_router_logits=output_router_logits,
        return_dict=return_dict,
        **kwargs,
    )


def _mtp_forward_text(
    self,
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    position_ids: torch.Tensor,
    cache_position: torch.Tensor | None,
    mtp_shifted_input_ids: tuple[torch.Tensor, ...],
    attention_mask: torch.Tensor | None,
    past_key_values: Cache | None,
    use_cache: bool,
    output_attentions: bool | None,
    output_hidden_states: bool | None,
    output_router_logits: bool | None,
    return_dict: bool | None,
    **kwargs,
) -> MoeV3ModelOutputWithPast | tuple:
    """Run the backbone and packed MTP layers on the local sequence shard."""
    output_attentions = (
        self.config.output_attentions if output_attentions is None else output_attentions
    )
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    output_router_logits = (
        output_router_logits if output_router_logits is not None else self.config.output_router_logits
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict
    if use_cache and past_key_values is None:
        past_key_values = DynamicCache()

    if inputs_embeds is None:
        inputs_embeds = self.word_embeddings(input_ids)
    batch_size, seq_length = inputs_embeds.shape[:2]
    past_seen_tokens = (
        past_key_values.get_seq_length(layer_idx=self.config.layer_group_size - 1)
        if past_key_values is not None else 0
    )

    # Flash attention consumes global cu metadata. Eager and SDPA need the
    # same sample boundaries represented in their local causal mask.
    cu = kwargs.get("cu_seq_lens_q")
    if not self._use_flash_attention_2 and cu is not None and not past_seen_tokens:
        segments = cu_seqlens_to_segment_ids(cu, seq_length).to(inputs_embeds.device)
        allowed = segments[:, :, None].eq(segments[:, None, :]).tril()
        allowed &= segments[:, None, :].ne(0)
        attention_mask = inputs_embeds.new_zeros(allowed.shape).masked_fill_(
            ~allowed, torch.finfo(inputs_embeds.dtype).min
        ).unsqueeze(1)
    elif self._use_sdpa and not output_attentions:
        attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
            attention_mask,
            (batch_size, seq_length),
            inputs_embeds,
            past_seen_tokens,
        )
    elif not self._use_flash_attention_2:
        attention_mask = _prepare_4d_causal_attention_mask(
            attention_mask, (batch_size, seq_length), inputs_embeds, past_seen_tokens
        )

    hidden_states = inputs_embeds

    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    all_router_logits = () if output_router_logits else None
    next_cache = None
    split = len(self.layers) - self.num_nextn_predict_layers
    metadata = dict(
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_values,
        output_attentions=output_attentions,
        output_router_logits=output_router_logits,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=kwargs.get("cu_seq_lens_k"),
        max_length_q=kwargs.get("max_length_q"),
        max_length_k=kwargs.get("max_length_k"),
    )
    backbone_kwargs = dict(metadata, cache_position=cache_position)
    mtp_hidden_states = []
    for index, layer in enumerate(self.layers):
        if index == split:
            main_hidden_states = self.norm(hidden_states)
            hidden_states = main_hidden_states
            if self._mtp_detach_heads:
                hidden_states = hidden_states.detach()
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    # Reentrant checkpointing needs a differentiable input.
                    hidden_states.requires_grad_(True)
        if output_hidden_states:
            all_hidden_states += (main_hidden_states if index == split else hidden_states,)
        if index < split:
            args = (hidden_states,)
            layer_kwargs = backbone_kwargs
        else:
            embeds = self.word_embeddings(mtp_shifted_input_ids[index - split])
            if self._mtp_detach_heads:
                embeds = embeds.detach()
            args = (embeds, hidden_states)
            layer_kwargs = metadata
        if self.gradient_checkpointing and self.training:
            layer_outputs = self._gradient_checkpointing_func(
                partial(layer.__call__, **layer_kwargs), *args
            )
        else:
            layer_outputs = layer(*args, **layer_kwargs)
        hidden_states = layer_outputs[0]
        if index >= split:
            mtp_hidden_states.append(hidden_states)
        if use_cache:
            next_cache = layer_outputs[2 if output_attentions else 1]
        if output_attentions:
            all_self_attns += (layer_outputs[1],)
        if output_router_logits and layer_outputs[-1] is not None:
            all_router_logits += (layer_outputs[-1],)

    if output_hidden_states:
        all_hidden_states += (hidden_states,)
    if not return_dict:
        return tuple(
            v
            for v in [main_hidden_states, next_cache, all_hidden_states, all_self_attns, all_router_logits]
            if v is not None
        )
    return MoeV3ModelOutputWithPast(
        last_hidden_state=main_hidden_states,
        past_key_values=next_cache,
        hidden_states=all_hidden_states,
        mtp_hidden_states=mtp_hidden_states,
        attentions=all_self_attns,
        router_logits=all_router_logits,
    )


def _mtp_lm_forward(
    self,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    past_key_values: Cache | None = None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.Tensor | None = None,
    use_cache: bool | None = None,
    output_attentions: bool | None = None,
    output_hidden_states: bool | None = None,
    output_router_logits: bool | None = None,
    return_dict: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    **kwargs,
) -> MoEV3CausalLMOutputWithPast | tuple:
    """Use the native LM for all projections and preserve its tuple contract."""
    if output_router_logits is None:
        output_router_logits = self.config.output_router_logits
    # The native LM needs named decoder outputs to read mtp_hidden_states.
    outputs = BailingMoeV3ForCausalLM.forward(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        labels=labels,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        output_router_logits=output_router_logits,
        return_dict=True,
        logits_to_keep=logits_to_keep,
        **kwargs,
    )
    if return_dict is None:
        return_dict = self.config.use_return_dict
    if return_dict:
        return outputs

    # Preserve the native tuple order, including the optional aux loss slot.
    result = (outputs.logits,) + tuple(
        value
        for value in (
            outputs.past_key_values, outputs.hidden_states, outputs.attentions, outputs.router_logits
        )
        if value is not None
    )
    if output_router_logits:
        result = (outputs.aux_loss,) + result
    return (outputs.loss,) + result if outputs.loss is not None else result


class BailingV3WeightConverter(BaseWeightConverter):
    @override
    def get_hf_gate_bias_name(self):
        return "gate.expert_bias"

    @override
    def validate_hf_export(
        self, source_weight_map: dict[str, str], exported_weight_map: dict[str, str]
    ) -> None:
        """Check the trained tail layers after conversion back to HF names."""
        start = self.config.num_hidden_layers
        for index in range(start, start + self.config.num_nextn_predict_layers):
            prefix = f"model.layers.{index}."
            expected = {key for key in source_weight_map if key.startswith(prefix)}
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
    def get_weight_converter(self, parallel_context, model_path):
        return BailingV3WeightConverter(self, parallel_context, model_path)

    @override
    def get_optimizer_recipe(self, optimizer_name: str) -> OptimizerRecipe:
        if optimizer_name == "muon":
            from .optimizer_recipe import get_muon_recipe

            return get_muon_recipe(self)
        return super().get_optimizer_recipe(optimizer_name)

    def get_flops_class(self):
        """Bailing v3 flops recipe (hybrid MLA+KDA attention, dense+MoE FFN, MTP)."""
        from .mfu import BailingMoeV3Flops

        return BailingMoeV3Flops

    def __init__(self, config: BailingMoeV3Config) -> None:
        self._pre_init_patches(config)
        super().__init__(config)
        # Bailing appends MTP layers to model.layers instead of a standalone mtp module.
        self.mtp_module_names = tuple(
            f"model.layers.{i}"
            for i in range(self.model.config.num_hidden_layers, len(self.model.layers))
        )
        if self.num_nextn_predict_layers:
            self.model.forward = MethodType(_mtp_decoder_forward, self.model)
            self.model._forward_text = MethodType(_mtp_forward_text, self.model)
            self.forward = MethodType(_mtp_lm_forward, self)

    @override
    def get_sequence_parallel_input_slicing_spec(self) -> SequenceParallelInputSlicingSpec:
        if not self.num_nextn_predict_layers:
            return super().get_sequence_parallel_input_slicing_spec()
        # Both LM and direct decoder calls prepare global inputs before slicing.
        return SequenceParallelInputSlicingSpec(
            self.model,
            _mtp_forward_text,
            forward_name="_forward_text",
            sliced_inputs=(
                ("input_ids", 1),
                ("inputs_embeds", 1),
                ("position_ids", -1),
                ("cache_position", -1),
                ("mtp_shifted_input_ids", 1),
            ),
            padded_inputs=(
                *SequenceParallelInputSlicingSpec.padded_inputs,
                ("cache_position", SequencePadding.POSITION),
            ),
        )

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
