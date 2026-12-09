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
"""Packed MTP forwards adapted from modeling_bailing_moe_v3."""

from functools import partial
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.modeling_attn_mask_utils import (
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)

from ..modules.mtp import project_mtp
from .modeling_bailing_moe_v3 import (
    MoEV3CausalLMOutputWithPast,
    MoeV3ModelOutputWithPast,
    logger,
    roll_tensor,
)


def _shift_mtp_inputs(
    input_ids: torch.Tensor,
    cu_seq_lens: Optional[torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    num_layers: int,
) -> Tuple[torch.Tensor, ...]:
    from torchturbo.utils.flash_attn_utils import cu_seqlens_to_segment_ids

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


def decoder_forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_router_logits: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    mtp_shifted_input_ids: Optional[Tuple[torch.Tensor, ...]] = None,
    **kwargs,
) -> Union[Tuple, MoeV3ModelOutputWithPast]:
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
    use_cache = use_cache if use_cache is not None else self.config.use_cache

    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Specify exactly one of input_ids and inputs_embeds")
    if self.gradient_checkpointing and self.training and use_cache:
        logger.warning_once("Disabling use_cache during gradient checkpointing.")
        use_cache = False

    if use_cache and past_key_values is None:
        past_key_values = DynamicCache()

    if mtp_shifted_input_ids is None:
        # Direct decoder calls have no outer LM to prepare the shifts.
        if input_ids is None:
            raise ValueError("MTP requires input_ids or precomputed mtp_shifted_input_ids")
        mtp_shifted_input_ids = _shift_mtp_inputs(
            input_ids, kwargs.get("cu_seq_lens_q"), attention_mask, self.num_nextn_predict_layers
        )

    if inputs_embeds is None:
        inputs_embeds = self.word_embeddings(input_ids)

    batch_size, seq_length = inputs_embeds.shape[:2]
    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position: torch.Tensor = torch.arange(
            past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
        )

    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    past_seen_tokens = (
        past_key_values.get_seq_length(layer_idx=self.config.layer_group_size - 1)
        if past_key_values is not None else 0
    )

    # Keep the 2D FA2 mask: nonzero segment IDs also encode packing boundaries.
    if self._use_sdpa and not output_attentions:
        # output_attentions=True can not be supported when using SDPA, and we fall back on
        # the manual implementation that requires a 4D causal mask in all cases.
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
        cu_seq_lens_q=kwargs.get("cu_seq_lens_q"),
        cu_seq_lens_k=kwargs.get("cu_seq_lens_k"),
        max_length_q=kwargs.get("max_length_q"),
        max_length_k=kwargs.get("max_length_k"),
    )
    backbone_kwargs = dict(metadata, cache_position=cache_position)
    mtp_hidden_states = []
    if len(mtp_shifted_input_ids) != self.num_nextn_predict_layers:
        raise ValueError("Expected one shifted input per MTP layer")
    for index, layer in enumerate(self.layers):
        if index == split:
            main_hidden_states = self.norm(hidden_states)
            hidden_states = main_hidden_states
            if self.config.mtp_detach_from_backbone:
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
            if self.config.mtp_detach_from_backbone:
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


def lm_forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_router_logits: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    **kwargs,
) -> Union[Tuple, MoEV3CausalLMOutputWithPast]:
    """Shift tokens before SP slicing and project each MTP stream independently."""
    if output_router_logits is None:
        output_router_logits = self.config.output_router_logits
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict
    decoder_kwargs = kwargs
    if input_ids is not None and "mtp_shifted_input_ids" not in kwargs:
        shifted_ids = _shift_mtp_inputs(
            input_ids, kwargs.get("cu_seq_lens_q"), attention_mask, self.num_nextn_predict_layers
        )
        decoder_kwargs = {**kwargs, "mtp_shifted_input_ids": shifted_ids}
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        output_router_logits=output_router_logits,
        return_dict=True,
        **decoder_kwargs,
    )

    loss = None
    all_mtp_loss = None
    hidden_states = outputs[0]
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    logits = self.lm_head(hidden_states[:, slice_indices, :])
    logits = logits.float()

    if labels is not None:
        loss = self.loss_function(logits, labels, self.config.vocab_size, **kwargs)

    all_mtp_logits = [
        project_mtp(
            self.lm_head,
            hidden[:, slice_indices, :],
            detach_weight=self.config.mtp_detach_from_backbone,
        ).float()
        for hidden in outputs.mtp_hidden_states
    ]
    if labels is not None:
        all_mtp_loss = []
        shifted_labels = labels
        for prediction in all_mtp_logits:
            shifted_labels, _ = roll_tensor(shifted_labels, shifts=-1, dims=-1, fill_value=-100)
            head_loss = self.loss_function(
                prediction.reshape(-1, self.config.vocab_size),
                shifted_labels.to(prediction.device).reshape(-1),
                self.config.vocab_size,
                **kwargs,
            )
            loss = loss + self.mtp_loss_scaling_factor * head_loss
            all_mtp_loss.append(head_loss)

    if not return_dict:
        output = (logits,) + tuple(
            value for value in (outputs.past_key_values, outputs.hidden_states, outputs.attentions)
            if value is not None
        )
        if output_router_logits:
            output = (None,) + output
        return (loss,) + output if loss is not None else output

    return MoEV3CausalLMOutputWithPast(
        loss=loss,
        mtp_loss=all_mtp_loss,
        aux_loss=None,
        logits=logits,
        mtp_logits=all_mtp_logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
    )
