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
"""MTP forwards for the Bailing VL model after media fusion."""

from functools import partial
from typing import Any, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache

from ..modules.mtp import project_mtp
from .modeling_bailing_moe_v3_vl import (
    BailingMoeV3VLCausalLMOutputWithPast,
    MoeV3ModelOutputWithPast,
)


def text_forward(
    self,
    *,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    text_position_ids: torch.Tensor,
    mtp_shifted_input_ids: tuple[torch.Tensor, ...],
    past_key_values: Cache | None = None,
    cache_position: torch.Tensor | None = None,
    use_cache: bool | None = None,
    output_attentions: bool | None = None,
    output_hidden_states: bool | None = None,
    output_router_logits: bool | None = None,
    return_dict: bool = True,
    **kwargs: Any,
) -> MoeV3ModelOutputWithPast | tuple:
    """Consume the positions and shifted IDs prepared by the VL model before SP."""
    output_attentions = (
        self.config.output_attentions
        if output_attentions is None
        else output_attentions
    )
    output_hidden_states = (
        self.config.output_hidden_states
        if output_hidden_states is None
        else output_hidden_states
    )
    output_router_logits = (
        self.config.output_router_logits
        if output_router_logits is None
        else output_router_logits
    )
    use_cache = self.config.use_cache if use_cache is None else use_cache
    if self.gradient_checkpointing and self.training:
        use_cache = False
    if use_cache and past_key_values is None:
        past_key_values = DynamicCache()
    attention_layer = self.config.full_attention_layer_ids[0]
    past_length = (
        past_key_values.get_seq_length(attention_layer)
        if past_key_values is not None
        else 0
    )
    if cache_position is None:
        cache_position = torch.arange(
            past_length, past_length + inputs_embeds.shape[1], device=inputs_embeds.device
        )
    hidden_states = inputs_embeds
    position_embeddings = self.rotary_emb(hidden_states, position_ids)
    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    all_router_logits = () if output_router_logits else None
    layer_kwargs = dict(
        position_ids=text_position_ids,
        past_key_value=past_key_values,
        output_attentions=output_attentions,
        output_router_logits=output_router_logits,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    for layer in self.layers[: self.config.num_hidden_layers]:
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        if self.gradient_checkpointing and self.training:
            outputs = self._gradient_checkpointing_func(
                partial(layer.__call__, cache_position=cache_position, **layer_kwargs),
                hidden_states,
            )
        else:
            outputs = layer(
                hidden_states, cache_position=cache_position, **layer_kwargs
            )
        hidden_states = outputs[0]
        if output_attentions:
            all_self_attns += (outputs[1],)
        if output_router_logits and outputs[-1] is not None:
            all_router_logits += (outputs[-1],)
    main_hidden_states = self.norm(hidden_states)
    hidden_states = main_hidden_states
    if output_hidden_states:
        all_hidden_states += (main_hidden_states,)
    if self.config.mtp_detach_from_backbone:
        hidden_states = hidden_states.detach()
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            # Reentrant checkpointing needs a differentiable leaf that
            # has no autograd edge back to the backbone.
            hidden_states.requires_grad_(True)
    mtp_hidden_states = []
    for index, layer in enumerate(self.layers[self.config.num_hidden_layers :]):
        shifted_embeds = self.word_embeddings(mtp_shifted_input_ids[index])
        if self.config.mtp_detach_from_backbone:
            shifted_embeds = shifted_embeds.detach()
        if self.gradient_checkpointing and self.training:
            outputs = self._gradient_checkpointing_func(
                partial(layer.__call__, **layer_kwargs), shifted_embeds, hidden_states
            )
        else:
            outputs = layer(shifted_embeds, hidden_states, **layer_kwargs)
        hidden_states = outputs[0]
        mtp_hidden_states.append(hidden_states)
    result = MoeV3ModelOutputWithPast(
        last_hidden_state=main_hidden_states,
        past_key_values=past_key_values if use_cache else None,
        hidden_states=all_hidden_states,
        mtp_hidden_states=tuple(mtp_hidden_states),
        attentions=all_self_attns,
        router_logits=all_router_logits,
    )
    return result if return_dict else result.to_tuple()


def lm_forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    mm_token_type_ids: Optional[torch.IntTensor] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    **kwargs: Any,
) -> Union[Tuple, BailingMoeV3VLCausalLMOutputWithPast]:
    """Project policy and MTP states through the shared output module."""
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        projector=self.linear_proj,
        **kwargs,
    )

    hidden_states = outputs[0]

    slice_indices = (
        slice(-logits_to_keep, None)
        if isinstance(logits_to_keep, int)
        else logits_to_keep
    )
    logits = self.lm_head(hidden_states[:, slice_indices, :])

    mtp_hidden_states = outputs.mtp_hidden_states
    mtp_logits = tuple(
        project_mtp(
            self.lm_head,
            hidden[:, slice_indices, :],
            detach_weight=self.config.text_config.mtp_detach_from_backbone,
        )
        for hidden in mtp_hidden_states
    )
    loss = None
    mtp_losses = None
    if labels is not None:
        loss = self.loss_function(
            logits=logits,
            labels=labels,
            vocab_size=self.config.text_config.vocab_size,
        )
        mtp_losses = tuple(
            self.loss_function(
                logits=prediction,
                labels=F.pad(labels[:, offset:], (0, offset), value=-100),
                vocab_size=self.config.text_config.vocab_size,
            )
            for offset, prediction in enumerate(mtp_logits, start=1)
        )
        loss = (
            loss + sum(mtp_losses) * self.config.text_config.mtp_loss_scaling_factor
        )
    return BailingMoeV3VLCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
        rope_deltas=outputs.rope_deltas,
        mtp_hidden_states=mtp_hidden_states,
        mtp_logits=mtp_logits,
        mtp_loss=mtp_losses,
    )
