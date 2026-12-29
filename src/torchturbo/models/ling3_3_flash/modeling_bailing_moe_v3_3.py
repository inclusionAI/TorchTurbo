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
"""PyTorch implementation of BailingMoE V3.3 vision-language models."""

import math
from bisect import bisect_left
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn
from transformers import DynamicLayer
from transformers import __version__ as transformers_version
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation.utils import GenerationMixin
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.utils import (
    ModelOutput,
    TransformersKwargs,
    add_start_docstrings,
    logging,
)
from transformers.utils.deprecation import deprecate_kwarg

from ..bailing_hybrid.naive_kda import NaiveShortConvolution as ShortConvolution
from ..bailing_hybrid.naive_kda import RMSNormGated as FusedRMSNormGated
from ..bailing_hybrid.naive_kda import naive_chunk_kda_wrapper as chunk_kda
from ..bailing_hybrid.naive_kda import (
    naive_recurrent_kda_wrapper as fused_recurrent_kda,
)
from ..bailing_moe_v3_vl.configuration_bailing_moe_v3_vl import Qwen3VLMoeVisionConfig
from ..bailing_moe_v3_vl.modeling_bailing_moe_v3_vl import _eager_causal_mask
from .configuration_ling3_3_flash import Ling33FlashConfig, Ling33FlashTextConfig

try:
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except ImportError:
    _flash_attn_varlen_func = None


def _bailing_flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q=None,
    max_seqlen_k=None,
    seqused_q=None,
    seqused_k=None,
    page_table=None,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=1,
    pack_gqa=None,
    sm_margin=0,
    return_softmax_lse=False,
    sinks=None,
    out=None,
):
    """Apply variable-length FlashAttention to packed vision sequences."""
    if _flash_attn_varlen_func is None:
        raise ImportError("flash-attn is required for CUDA vision attention")
    result = _flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        return_attn_probs=return_softmax_lse,
        block_table=page_table,
    )
    if isinstance(result, tuple):
        result = result[0]
    if out is not None:
        out.copy_(result)
        return out
    return result


def roll_tensor(tensor, shifts=-1, dims=-1, fill_value=0):
    """Roll a tensor, fill the selected slice, and return the result and its sum."""
    rolled_tensor = torch.roll(tensor, shifts=shifts, dims=dims)
    rolled_tensor.select(dims, shifts).fill_(fill_value)
    return rolled_tensor, rolled_tensor.sum()


def _compute_bailing_default_rope_parameters(config, device=None, seq_len=None, layer_type=None):
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    if layer_type is not None and layer_type in rope_parameters:
        rope_parameters = rope_parameters[layer_type]
    base = rope_parameters.get(
        "rope_theta", getattr(config, "rope_theta", getattr(config, "default_theta", 10000.0))
    )
    # The VL decoder passes the rotary width as head_dim, so the full width must be rotated.
    partial_rotary_factor = getattr(
        config, "partial_rotary_factor", rope_parameters.get("partial_rotary_factor", 1.0)
    )
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        base
        ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
    )
    return inv_freq, 1.0


logger = logging.get_logger(__name__)


def index_first_axis(x, indices):
    other_shape = x.shape[1:]
    second_dim = other_shape.numel()
    return torch.gather(
        rearrange(x, "b ... -> b (...)"),
        0,
        repeat(indices, "z -> z d", d=second_dim),
    ).reshape(-1, *other_shape)


def index_put_first_axis(x, indices, first_axis_dim):
    y = torch.zeros(first_axis_dim, *x.shape[1:], device=x.device, dtype=x.dtype)
    y[indices] = x
    return y


def pad_input(
    hidden_states: torch.Tensor,
    indices: torch.LongTensor,
    batch_size: int,
    seq_len: int,
) -> torch.Tensor:
    output = index_put_first_axis(hidden_states, indices, batch_size * seq_len)
    return rearrange(output, "(b s) ... -> b s ...", b=batch_size)


def _get_unpad_data(attention_mask):
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.torch.int32), (1, 0))
    return (
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )


class BailingMoeV3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class BailingMoeV3GroupRMSNorm(nn.Module):
    def __init__(self, hidden_size, group_norm_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.group_norm_size = group_norm_size
        assert hidden_size % group_norm_size == 0, (
            "hidden_size must be divisible by group_norm_size"
        )
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        input_shape = hidden_states.size()
        group_input_shape = input_shape[:-1] + (
            self.group_norm_size,
            input_shape[-1] // self.group_norm_size,
        )
        hidden_states = hidden_states.view(group_input_shape)
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype).view(input_shape)


ALL_LAYERNORM_LAYERS.append(BailingMoeV3RMSNorm)


class BailingMoeV3VLRotaryEmbedding(nn.Module):
    """Interleave temporal, height, and width frequencies for multimodal RoPE."""

    inv_freq: torch.Tensor

    def __init__(self, config: Ling33FlashTextConfig, device=None):
        super().__init__()
        # Older configs use "type" instead of "rope_type".
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = deepcopy(config)
        self.config.head_dim = config.qk_rope_head_dim
        self.config.partial_rotary_factor = 1.0
        self.rope_init_fn = (
            _compute_bailing_default_rope_parameters
            if self.rope_type == "default"
            else ROPE_INIT_FUNCTIONS[self.rope_type]
        )

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        # Non-persistent buffers may be uninitialized after loading from the meta device.
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)
        self._inv_freq_initialized = False

        self.mrope_section = getattr(config, "mrope_section", [12, 10, 10])

    def _ensure_inv_freq_initialized(self, device):
        if self._inv_freq_initialized and self.inv_freq.device == device:
            return
        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.inv_freq = inv_freq
        self.original_inv_freq = inv_freq.clone()
        self._inv_freq_initialized = True

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        self._ensure_inv_freq_initialized(x.device)
        # Expand text positions to the same three axes used by visual tokens.
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()

        device_type = (
            x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        )
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
            cos, sin = self.apply_video_rope(cos, sin, self.mrope_section)

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def apply_video_rope(self, cos, sin, mrope_section):
        """Interleave height and width channels before the temporal channels in each rotary half."""
        section = list(mrope_section)
        section = [section[0], section[1] + section[2]]
        section = section * 2
        section = section[::-1]

        index = 0
        result_cos = []
        result_sin = []
        for i, sec in enumerate(section):
            if i % 2 == 0:
                for j in range(sec):
                    row = 1 if j % 2 == 0 else 2
                    result_cos.append(cos[row, ..., index : index + 1])
                    result_sin.append(sin[row, ..., index : index + 1])
                    index += 1
            else:
                result_cos.append(cos[0, ..., index : index + sec])
                result_sin.append(sin[0, ..., index : index + sec])
                index += sec

        return torch.cat(result_cos, dim=-1), torch.cat(result_sin, dim=-1)


# Copied from transformers.models.llama.modeling_llama.rotate_half
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Copied from transformers.models.llama.modeling_llama.apply_rotary_pos_emb
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Apply RoPE to the leading query and key channels, preserving the remaining channels."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


class BailingMoeV3MLP(nn.Module):
    def __init__(
        self,
        config: Ling33FlashTextConfig,
        intermediate_size: int,
        swiglu_limit: float | None = None,
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        self.swiglu_limit = swiglu_limit

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.config.use_power_adaptive_activation:
            # PowLU keeps SiLU on the non-positive half and evaluates powers in FP32.
            g = gate.float()
            positive = torch.where(g > 0, g, 1.0)
            exponent = self.config.power_adaptive_m / (positive.sqrt() + 1.0)
            act = torch.where(g > 0, positive.pow(exponent), g) * torch.sigmoid(g)
            return self.down_proj((act * up.float()).to(x.dtype))
        gate = self.act_fn(gate)
        if self.swiglu_limit is not None:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(gate * up)


class BailingMoeV3Gate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts

        self.n_group = config.n_group
        self.topk_group = config.topk_group

        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty((self.num_experts, self.gating_dim)))
        self.routed_scaling_factor = config.routed_scaling_factor

        self.expert_bias = nn.Parameter(
            torch.zeros((self.num_experts,), dtype=torch.float32),
            requires_grad=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        from torch.nn import init

        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def group_limited_topk(
        self,
        scores: torch.Tensor,
    ):
        if not self.n_group or not self.topk_group or self.topk_group >= self.n_group:
            return scores.topk(self.top_k, dim=-1)
        num_tokens, _ = scores.size()
        group_scores = scores.view(num_tokens, self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)

        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(num_tokens, self.n_group, self.num_experts // self.n_group)
            .reshape(num_tokens, -1)
        )

        masked_scores = scores.masked_fill(~score_mask.bool(), float("-inf"))
        probs, top_indices = torch.topk(masked_scores, k=self.top_k, dim=-1)

        return probs, top_indices

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))

        scores = torch.sigmoid(logits.float()).type_as(logits)

        scores_for_routing = scores + self.expert_bias
        _, topk_idx = self.group_limited_topk(scores_for_routing)

        scores = torch.gather(scores, dim=1, index=topk_idx).type_as(logits)

        topk_weight = (
            scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if self.top_k > 1 else scores
        )
        topk_weight = topk_weight * self.routed_scaling_factor

        return topk_idx, topk_weight, logits


class BailingMoeV3SparseMoeBlock(nn.Module):
    """Combine routed experts with optional shared experts."""

    @staticmethod
    def _get_swiglu_limit(limit_list, layer_idx):
        if limit_list is None or not 0 <= layer_idx < len(limit_list):
            return None
        return limit_list[layer_idx] or None

    def __init__(self, config: Ling33FlashTextConfig, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.num_experts_per_tok = config.num_experts_per_tok
        self.expert_swiglu_limit = self._get_swiglu_limit(
            getattr(config, "expert_swiglu_limit_list", None), layer_idx
        )
        self.share_expert_swiglu_limit = self._get_swiglu_limit(
            getattr(config, "share_expert_swiglu_limit_list", None), layer_idx
        )
        # Only routed experts operate in latent space. Shared experts keep the
        # original hidden width, and routing can consume either representation.
        expert_config = config
        if config.use_latent_moe:
            width = int(config.hidden_size / config.latent_moe_scale_factor)
            self.latent_down_proj = nn.Linear(config.hidden_size, width, bias=False)
            self.latent_up_proj = nn.Linear(width, config.hidden_size, bias=False)
            expert_config = deepcopy(config)
            expert_config.hidden_size = width
        self._setup_experts(expert_config)
        self.gate = BailingMoeV3Gate(expert_config if config.latent_moe_route_on_latent else config)
        if config.num_shared_experts is not None:
            self.shared_experts = BailingMoeV3MLP(
                config=config,
                intermediate_size=config.moe_shared_expert_intermediate_size
                * config.num_shared_experts,
                swiglu_limit=self.share_expert_swiglu_limit,
            )

    def _setup_experts(self, expert_config):
        self.experts = nn.ModuleList(
            [
                BailingMoeV3MLP(
                    config=expert_config,
                    intermediate_size=self.config.moe_intermediate_size,
                    swiglu_limit=self.expert_swiglu_limit,
                )
                for _ in range(self.config.num_experts)
            ]
        )

    def forward(self, hidden_states):
        identity = hidden_states
        if self.config.use_latent_moe:
            hidden_states = self.latent_down_proj(identity)
        bsz, seq_len, h = hidden_states.shape
        router_input = hidden_states if self.config.latent_moe_route_on_latent else identity
        topk_idx, topk_weight, router_logits = self.gate(router_input)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        flat_topk_idx = topk_idx.view(-1)
        if self.training:
            hidden_states = hidden_states.repeat_interleave(self.num_experts_per_tok, dim=0)
            y = torch.empty_like(hidden_states)
            for i, expert in enumerate(self.experts):
                y[flat_topk_idx == i] = expert(hidden_states[flat_topk_idx == i])
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.to(hidden_states.dtype).view(bsz, seq_len, h)
        else:
            y = self.moe_infer(hidden_states, topk_idx, topk_weight).view(bsz, seq_len, h)
        if self.config.use_latent_moe:
            y = self.latent_up_proj(y)
        if self.config.num_shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y, (router_logits.view(bsz, seq_len, -1), topk_idx.view(bsz, seq_len, -1))

    @torch.no_grad()
    def moe_infer(self, x, topk_ids, topk_weight):
        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(self.experts)))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]
        tokens_per_expert = tokens_per_expert.cpu().numpy()
        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            expert = self.experts[i]
            tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
            expert_out = expert(tokens_for_this_expert)
            outputs.append(expert_out.to(x.device))
            start_idx = end_idx

        outs = torch.cat(outputs, dim=0) if len(outputs) else sorted_tokens.new_empty(0)
        new_x = torch.empty_like(outs)
        new_x[idxs] = outs
        final_out = (
            new_x.view(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )
        return final_out


# Vision encoder based on Qwen3 ViT.
class Qwen3VLMoeVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


def _conv3d_patch_embed_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, kernel_size
):
    """Project non-overlapping patches with a linear operation to preserve BF16 rounding."""
    k1, k2, k3 = tuple(kernel_size)
    x = x.unfold(2, k1, k1).unfold(3, k2, k2).unfold(4, k3, k3)
    n, dp, hp, wp = x.shape[0], x.shape[2], x.shape[3], x.shape[4]
    x = x.permute(0, 2, 3, 4, 1, 5, 6, 7).reshape(n, dp, hp, wp, -1)
    x = F.linear(x, weight.reshape(weight.shape[0], -1), bias)
    return x.permute(0, 4, 1, 2, 3)


class Qwen3VLMoeVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(
            self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = hidden_states.to(dtype=target_dtype)
        hidden_states = _conv3d_patch_embed_linear(
            hidden_states, self.proj.weight, self.proj.bias, self.proj.kernel_size
        ).view(-1, self.embed_dim)
        return hidden_states


class Qwen3VLMoeVisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(seq, self.inv_freq)
        return freqs


class Qwen3VLMoeVisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen3VLMoeVisionConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.disable_merger_proj = getattr(config, "disable_merger_proj", False)
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6
        )
        if not self.disable_merger_proj:
            self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
            self.act_fn = nn.GELU()
            self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(
            -1, self.hidden_size
        )
        if not self.disable_merger_proj:
            x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


def _bailing_vision_apply_rotary_pos_emb(q, k, cos, sin):
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos = cos.unsqueeze(1).float()
    sin = sin.unsqueeze(1).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if cos.size(-1) * 2 == q.shape[-1]:
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
    return _bailing_vision_apply_rotary_pos_emb(q, k, cos, sin)


class Qwen3VLMoeVisionAttention(nn.Module):
    def __init__(self, config: Qwen3VLMoeVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        input_was_2d = hidden_states.dim() == 2
        if input_was_2d:
            hidden_states = hidden_states.unsqueeze(1)
        seq_length = hidden_states.shape[0]
        x = hidden_states.transpose(0, 1).contiguous()
        qkv = self.qkv(x)
        query_states, key_states, value_states = qkv.split([self.dim, self.dim, self.dim], dim=-1)
        query_states = query_states.reshape(seq_length, self.num_heads, self.head_dim).contiguous()
        key_states = key_states.reshape(seq_length, self.num_heads, self.head_dim).contiguous()
        value_states = value_states.reshape(seq_length, self.num_heads, self.head_dim).contiguous()

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)
        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()

        if query_states.is_cuda and _flash_attn_varlen_func is not None:
            cu = cu_seqlens.to(device=query_states.device, dtype=torch.int32)
            seq_lens = cu[1:] - cu[:-1]
            max_seqlen = int(seq_lens.max().item())
            attn_output = _bailing_flash_attn_varlen_func(
                query_states,
                key_states,
                value_states,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                softmax_scale=None,
                causal=False,
            )
        else:
            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            q_splits = torch.split(query_states, lengths, dim=0)
            k_splits = torch.split(key_states, lengths, dim=0)
            v_splits = torch.split(value_states, lengths, dim=0)
            outs = []
            scale = self.scaling
            for q, k, v in zip(q_splits, k_splits, v_splits):
                q = q.transpose(0, 1).unsqueeze(0)
                k = k.transpose(0, 1).unsqueeze(0)
                v = v.transpose(0, 1).unsqueeze(0)
                o = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=False, scale=scale
                )
                outs.append(o.squeeze(0).transpose(0, 1))
            attn_output = torch.cat(outs, dim=0)

        attn_output = attn_output.reshape(1, seq_length, -1).contiguous()
        attn_output = self.proj(attn_output).reshape(seq_length, 1, -1).contiguous()
        if attn_output.shape[0] != seq_length or attn_output.shape[1] != 1:
            raise RuntimeError(
                f"bad vision attn output shape {tuple(attn_output.shape)} for seq_length={seq_length}"
            )
        return attn_output.squeeze(1) if input_was_2d else attn_output


class Qwen3VLMoeVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3VLMoeVisionAttention(config=config)
        self.mlp = Qwen3VLMoeVisionMLP(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        # Retain the singleton batch dimension to preserve BF16 normalization behavior.
        input_was_2d = hidden_states.dim() == 2
        if input_was_2d:
            hidden_states = hidden_states.unsqueeze(1)
        norm1 = self.norm1(hidden_states)
        attn = self.attn(
            norm1,
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + attn
        norm2 = self.norm2(hidden_states)
        mlp = self.mlp(norm2)
        hidden_states = hidden_states + mlp
        return hidden_states.squeeze(1) if input_was_2d else hidden_states


class BailingMoeV3VLVisionModel(PreTrainedModel):
    """Qwen3-based vision encoder with optional DeepStack feature merging."""

    config_class = Qwen3VLMoeVisionConfig
    _no_split_modules: ClassVar[list[str]] = ["Qwen3VLMoeVisionBlock"]

    def __init__(self, config: Qwen3VLMoeVisionConfig, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3VLMoeVisionPatchEmbed(config=config)

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen3VLMoeVisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList([Qwen3VLMoeVisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen3VLMoeVisionPatchMerger(config=config, use_postshuffle_norm=False)

        # Checkpoints without a merger projection omit the DeepStack merger weights.
        self.disable_merger_proj = getattr(config, "disable_merger_proj", False)
        self.deepstack_visual_indexes = list(getattr(config, "deepstack_visual_indexes", []) or [])
        self.use_deepstack = (not self.disable_merger_proj) and len(
            self.deepstack_visual_indexes
        ) > 0
        if self.use_deepstack:
            self.deepstack_merger_list = nn.ModuleList(
                [
                    Qwen3VLMoeVisionPatchMerger(config=config, use_postshuffle_norm=True)
                    for _ in range(len(self.deepstack_visual_indexes))
                ]
            )

        self.gradient_checkpointing = False

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build spatial rotary embeddings in patch merge order."""
        grid_list = grid_thw.tolist() if torch.is_tensor(grid_thw) else grid_thw
        pos_ids = []
        import numpy as _np

        for t, h, w in grid_list:
            h, w, t = int(h), int(w), int(t)
            m = int(self.spatial_merge_size)
            hpos_ids = _np.broadcast_to(_np.arange(h).reshape(h, 1), (h, w))
            h_div, w_div = h // m, w // m
            hpos_ids = hpos_ids.reshape(h_div, m, w_div, m).transpose(0, 2, 1, 3).flatten()
            wpos_ids = _np.broadcast_to(_np.arange(w).reshape(1, w), (h, w))
            wpos_ids = wpos_ids.reshape(h_div, m, w_div, m).transpose(0, 2, 1, 3).flatten()
            base = torch.from_numpy(_np.stack([hpos_ids, wpos_ids], axis=-1))
            pos_ids.append(base if t == 1 else base.repeat(t, 1))

        pos_ids = torch.cat(pos_ids, dim=0).to(self.pos_embed.weight.device, non_blocking=True)
        max_grid_size = max(max(int(h), int(w)) for _, h, w in grid_list)
        # Rebuild frequencies because meta initialization may leave non-persistent buffers empty.
        head_dim = self.config.hidden_size // self.config.num_heads
        rotary_dim = head_dim // 2
        inv_freq = 1.0 / (
            10000.0
            ** (
                torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=pos_ids.device)
                / rotary_dim
            )
        )
        t = torch.arange(max_grid_size, dtype=torch.float32, device=pos_ids.device)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        return cos[pos_ids].flatten(1), sin[pos_ids].flatten(1)

    def fast_pos_embed_interpolate(self, grid_thw):
        """Interpolate learned spatial embeddings for each input grid."""
        num_grid_per_side = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim
        outputs = []
        for t, h, w in grid_thw.tolist():
            h_idxs = torch.linspace(
                0,
                num_grid_per_side - 1,
                h,
                dtype=torch.float32,
                device=self.pos_embed.weight.device,
            )
            w_idxs = torch.linspace(
                0,
                num_grid_per_side - 1,
                w,
                dtype=torch.float32,
                device=self.pos_embed.weight.device,
            )

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            h_grid_idx = h_grid * num_grid_per_side
            indices = (h_grid_idx + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=self.pos_embed.weight.dtype)

            embeds = self.pos_embed(indices)
            embeds *= weights
            combined = embeds.sum(dim=0)
            combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)
            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)
            outputs.append(repeated)
        return torch.cat(outputs, dim=0)

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: raw pixel values, shape (total_patches, C*temporal_patch*patch*patch)
            grid_thw: (num_images_or_videos, 3) - temporal, height, width of each image/video

        Returns:
            merged hidden_states after vision encoding
        """
        hidden_states = self.patch_embed(hidden_states)

        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds

        position_embeddings = self.rot_pos_emb(grid_thw)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)

        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(
            dim=0,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        deepstack_feature_lists = []
        num_deepstack_captured = 0
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            if self.use_deepstack and layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[num_deepstack_captured](
                    hidden_states
                )
                deepstack_feature_lists.append(deepstack_feature)
                num_deepstack_captured += 1

        hidden_states = self.merger(hidden_states)
        if deepstack_feature_lists:
            hidden_states = torch.cat([hidden_states] + deepstack_feature_lists, dim=1)

        return hidden_states


# Copied from transformers.models.llama.modeling_llama.repeat_kv
def repeat_kv(hidden_states: torch.Tensor, n_rep: int, head_first: bool = True) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). If head_first is True, the hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    if n_rep == 1:
        return hidden_states
    if head_first:
        batch, num_key_value_heads, slen, head_dim = hidden_states.shape
        hidden_states = hidden_states[:, :, None, :, :].expand(
            batch, num_key_value_heads, n_rep, slen, head_dim
        )
        return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
    else:
        batch, slen, num_key_value_heads, head_dim = hidden_states.shape
        hidden_states = hidden_states[:, :, :, None, :].expand(
            batch, slen, num_key_value_heads, n_rep, head_dim
        )
        return hidden_states.reshape(batch, slen, num_key_value_heads * n_rep, head_dim)


def repeat_kv2(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat key and value heads for grouped-query attention."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv2(key, module.num_key_value_groups)
    value_states = repeat_kv2(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


def apply_rotary_pos_emb_interleave(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Rotate adjacent query and key channels using one frequency per pair."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    def rotate_pairs(x):
        half_dim = x.shape[-1] // 2
        x_pairs = x.reshape(*x.shape[:-1], half_dim, 2)
        x_even, x_odd = x_pairs.unbind(dim=-1)
        pair_cos = cos[..., :half_dim]
        pair_sin = sin[..., :half_dim]
        return torch.stack(
            (x_even * pair_cos - x_odd * pair_sin, x_odd * pair_cos + x_even * pair_sin),
            dim=-1,
        ).flatten(-2)

    return rotate_pairs(q), rotate_pairs(k)


def yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


class BailingCSAIndexer(nn.Module):
    """Short-sequence reference implementation. Top-k counts tokens, not blocks."""

    rms_norm_cls = BailingMoeV3RMSNorm

    def __init__(self, config):
        super().__init__()
        self.ratio = config.index_compress_ratio
        self.budget = config.index_topk // self.ratio
        self.heads = config.index_n_heads
        self.dim = config.index_head_dim
        self.rotary_dim = config.qk_rope_head_dim
        self.interleave = config.resolved_indexer_rope_interleave
        self.wq_b = nn.Linear(
            config.q_lora_rank or config.hidden_size, self.heads * self.dim, bias=False
        )
        self.wk = nn.Linear(config.hidden_size, self.dim, bias=False)
        self.weights_proj = nn.Linear(config.hidden_size, self.heads, bias=False)
        norm = nn.LayerNorm if config.index_k_norm_type == "layernorm" else self.rms_norm_cls
        self.k_norm = norm(self.dim, eps=config.index_k_norm_eps or config.rms_norm_eps)
        self.wk_gate = None
        if config.index_weighted_pooling:
            self.wk_gate = nn.Linear(config.hidden_size, self.dim, bias=False)
            self.wk_gate_ape = nn.Parameter(torch.zeros(self.ratio, self.dim, dtype=torch.float32))

    def _rotate(self, x, cos, sin):
        # Indexer uses leading rotary channels, unlike the main MLA projection.
        rot, rest = x[..., : self.rotary_dim], x[..., self.rotary_dim :]
        if self.interleave:
            rot, _ = apply_rotary_pos_emb_interleave(rot, rot, cos, sin)
        else:
            rot = rot * cos[:, None] + rotate_half(rot) * sin[:, None]
        return torch.cat((rot, rest), dim=-1)

    def cache_features(self, x, cos, sin):
        # Keep raw keys for the unfinished block across decode calls. Storing
        # features in DynamicCache also preserves beam reordering and cropping.
        fields = [cos.expand(x.shape[0], -1, -1), sin.expand(x.shape[0], -1, -1), self.wk(x)]
        if self.wk_gate is not None:
            fields.append(self.wk_gate(x))
        return torch.cat(fields, dim=-1).unsqueeze(1)

    def _pool(self, features):
        r, d = self.ratio, self.rotary_dim
        blocks = features.view(-1, r, features.size(-1))
        cos, sin = blocks[:, 0, :d], blocks[:, 0, d : 2 * d]
        raw = blocks[..., 2 * d : 2 * d + self.dim]
        gate = blocks[..., 2 * d + self.dim :] if self.wk_gate is not None else None
        keys = self._pool_keys(raw, gate)
        return self._rotate(keys[None, None], cos[None], sin[None])[0, 0]

    def _pool_keys(self, raw, gate):
        if gate is None:
            pooled = raw.float().mean(dim=1)
        else:
            logits = gate.float() + self.wk_gate_ape.float()
            pooled = (raw.float() * logits.softmax(dim=1)).sum(dim=1)
        return self.k_norm(pooled.to(raw.dtype))

    @torch.no_grad()
    def forward(self, x, q_lora, cos, sin, features, attention_mask):
        batch, length = x.shape[:2]
        total = features.size(2)
        positions = torch.arange(total, device=x.device)
        causal = positions[None, :] <= positions[-length:, None]
        visible = causal.expand(batch, -1, -1)
        if attention_mask is not None:
            visible = visible & (attention_mask[:, 0, :, :total] == 0)
        r = self.ratio
        if total < (self.budget + 1) * r:
            return visible

        queries = self.wq_b(q_lora).view(batch, length, self.heads, self.dim)
        queries = self._rotate(queries.transpose(1, 2), cos, sin)
        weights = self.weights_proj(x).float()
        selected = visible.clone()
        for b in range(batch):
            # Anchor blocks at the first visible token, including left padding
            # and independent segments in a block-diagonal causal mask.
            starts = visible[b].int().argmax(-1)
            for start in starts.unique().tolist():
                rows = (starts == start).nonzero(as_tuple=True)[0]
                count = (total - start) // r
                if count <= self.budget:
                    continue
                stop = start + count * r
                keys = self._pool(features[b, 0, start:stop])
                scores = torch.einsum("hqd,kd->qhk", queries[b, :, rows].float(), keys.float())
                scores = (scores.relu() * weights[b, rows, :, None]).sum(1)
                # Only completely visible blocks compete. Keep the causal prefix
                # of the trailing incomplete block outside the selection budget.
                tokens = visible[b, rows, start:stop].reshape(-1, count, r)
                complete = tokens.all(-1)
                scores.masked_fill_(~complete, -torch.inf)
                top = scores.topk(self.budget, dim=-1).indices
                keep = (~complete).scatter(1, top, True)
                selected[b, rows, start:stop] = (tokens & keep[..., None]).flatten(1)
        return selected


class BailingMoeV3MultiLatentAttention(nn.Module):
    """Multi-head latent attention with optional sparse token selection."""

    indexer_cls = BailingCSAIndexer

    def __init__(self, config: Ling33FlashTextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = 1
        self.attention_dropout = config.attention_dropout
        self.num_heads = config.num_attention_heads
        self.rope_theta = config.rope_theta
        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.gated_attention_proj_granularity_type = config.gated_attention_proj_granularity_type

        self.is_causal = True
        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                config.hidden_size, self.num_heads * self.qk_head_dim, bias=False
            )
        else:
            self.q_a_proj = nn.Linear(
                config.hidden_size, config.q_lora_rank, bias=config.use_qkv_bias
            )
            self.q_a_layernorm = BailingMoeV3RMSNorm(config.q_lora_rank, config.rms_norm_eps)
            self.q_b_proj = nn.Linear(
                config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
            )

        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.use_qkv_bias,
        )
        self.kv_a_layernorm = BailingMoeV3RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.indexer = None
        if config.index_compress_ratio > 1:
            self.indexer = self.indexer_cls(config)
            self.w_kc = nn.Parameter(
                torch.empty(self.num_heads, self.qk_nope_head_dim, self.kv_lora_rank)
            )
            self.w_vc = nn.Parameter(
                torch.empty(self.num_heads, self.kv_lora_rank, self.v_head_dim)
            )
            nn.init.normal_(self.w_kc, std=config.initializer_range)
            nn.init.normal_(self.w_vc, std=config.initializer_range)
        else:
            self.kv_b_proj = nn.Linear(
                self.kv_lora_rank,
                self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
                bias=False,
            )
        if self.gated_attention_proj_granularity_type is None:
            self.g_proj = None
        elif self.gated_attention_proj_granularity_type == "head_wise":
            self.g_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        elif self.gated_attention_proj_granularity_type == "element_wise":
            self.g_proj = nn.Linear(
                config.hidden_size, self.num_heads * self.v_head_dim, bias=False
            )

        self.dense = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.use_qkv_bias,
        )

        self.scaling = self.qk_head_dim ** (-0.5)
        if self.config.rope_scaling is not None:
            mscale_all_dim = self.config.rope_scaling.get("mscale_all_dim", 0)
            scaling_factor = self.config.rope_scaling.get("factor", 1.0)
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale

    def _project_qkv(self, hidden_states, position_embeddings):
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)

        if self.q_lora_rank is None:
            q_lora = hidden_states
            q_states = self.q_proj(hidden_states)
        else:
            q_lora = self.q_a_layernorm(self.q_a_proj(hidden_states))
            q_states = self.q_b_proj(q_lora)
        q_states = q_states.view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(
            q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )

        latent = self.kv_a_layernorm(k_pass)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        cos, sin = position_embeddings
        if self.config.rope_interleave:
            q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
        else:
            q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin)
        return q_lora, q_pass, q_rot, latent, k_rot

    def _project_output(self, attn_output, hidden_states):
        batch_size, seq_length = hidden_states.shape[:-1]
        if self.g_proj is not None:
            gate = self.g_proj(hidden_states)
            gate = F.sigmoid(gate.float()).type_as(hidden_states)
            if self.gated_attention_proj_granularity_type == "head_wise":
                attn_output = attn_output * gate[:, :, :, None]
            else:
                attn_output = attn_output * gate.view(
                    batch_size, seq_length, self.num_heads, self.v_head_dim
                )

        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        return self.dense(attn_output)

    def _eager_csa(self, query, key, keep):
        with torch.autocast(device_type=query.device.type, enabled=False):
            logits = torch.matmul(query.float(), key.float().transpose(-2, -1)) * self.scaling
            logits.masked_fill_(~keep[:, None], torch.finfo(logits.dtype).min)
            attn_weights = logits.softmax(-1).masked_fill(~keep[:, None], 0).to(query.dtype)
        context = torch.matmul(attn_weights, key[..., : self.kv_lora_rank])
        return torch.einsum("bhqr,hrd->bqhd", context, self.w_vc), attn_weights

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor] | None]:

        batch_size, seq_length = hidden_states.shape[:-1]
        cos, sin = position_embeddings
        q_lora, q_pass, q_rot, latent, k_rot = self._project_qkv(hidden_states, position_embeddings)
        if self.indexer is not None:
            q_pass = torch.einsum("bhqd,hdr->bhqr", q_pass, self.w_kc)
            query = torch.cat((q_pass, q_rot), dim=-1)
            key = torch.cat((latent.unsqueeze(1), k_rot), dim=-1)
            features = self.indexer.cache_features(hidden_states, cos, sin)
            if past_key_values is not None:
                key, features = past_key_values.update(key, features, self.layer_idx)
            keep = self.indexer(hidden_states, q_lora, cos, sin, features, attention_mask)
            attn_output, attn_weights = self._eager_csa(query, key, keep)
        else:
            key_shape = (batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)
            k_pass = self.kv_b_proj(latent).view(key_shape).transpose(1, 2)
            k_pass, value_states = torch.split(
                k_pass, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
            )
            k_rot = k_rot.expand(*k_pass.shape[:-1], -1)

            query_states = torch.cat((q_pass, q_rot), dim=-1)
            key_states = torch.cat((k_pass, k_rot), dim=-1)

            if past_key_values is not None:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx, cache_kwargs
                )

            if (
                self.config._attn_implementation == "flash_attention_2"
                and self.qk_head_dim != self.v_head_dim
            ):
                value_states = F.pad(value_states, [0, self.qk_head_dim - self.v_head_dim])

            attention_interface: Callable = eager_attention_forward

            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )

            if (
                self.config._attn_implementation == "flash_attention_2"
                and self.qk_head_dim != self.v_head_dim
            ):
                attn_output = attn_output[:, :, :, : self.v_head_dim]

        attn_output = self._project_output(attn_output, hidden_states)
        return attn_output, attn_weights, past_key_values


class BailingKDALayerCache(DynamicLayer):
    """Cache a fixed-size recurrent state for Kimi Delta Attention."""

    def __init__(self):
        super().__init__()
        self.tokens = 0

    def get_seq_length(self):
        return self.tokens

    def reorder_cache(self, beam_idx):
        if self.keys is not None:
            self.keys = self.keys.index_select(0, beam_idx.to(self.keys.device))
            self.values = tuple(v.index_select(0, beam_idx.to(v.device)) for v in self.values)


class BailingMoeV3KimiDeltaAttention(nn.Module):
    def __init__(self, config: Ling33FlashTextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.mode = "chunk"

        self.hidden_size = config.hidden_size
        self.conv_size = config.short_conv_kernel_size
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.head_k_dim = self.head_dim
        self.num_k_heads = self.num_heads
        self.no_kda_lora = config.no_kda_lora
        self.safe_gate = config.kda_safe_gate
        self.lower_bound = config.kda_lower_bound

        self.layer_idx = layer_idx

        assert self.mode in ["chunk", "fused_recurrent"], f"Not suppoerted mode `{self.mode}`."

        projection_k_size = self.head_k_dim * self.num_k_heads
        projection_size = self.head_dim * self.num_heads

        self.q_proj = nn.Linear(self.hidden_size, projection_k_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, projection_k_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, projection_size, bias=False)

        self.q_conv1d = ShortConvolution(
            hidden_size=projection_k_size,
            kernel_size=self.conv_size,
            activation="silu",
        )
        self.k_conv1d = ShortConvolution(
            hidden_size=projection_k_size,
            kernel_size=self.conv_size,
            activation="silu",
        )
        self.v_conv1d = ShortConvolution(
            hidden_size=projection_size,
            kernel_size=self.conv_size,
            activation="silu",
        )

        self.A_log = torch.nn.Parameter(
            torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16))
        )

        if self.no_kda_lora:
            self.f_proj = nn.Linear(self.hidden_size, projection_size, bias=False)
        else:
            self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
            self.f_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)

        self.dt_bias = nn.Parameter(torch.zeros(projection_size, dtype=torch.float32))

        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)

        if self.no_kda_lora:
            self.g_proj = nn.Linear(self.hidden_size, projection_size, bias=False)
        else:
            self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
            self.g_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)

        self.o_norm = FusedRMSNormGated(
            self.head_dim, eps=config.rms_norm_eps, activation="sigmoid"
        )
        self.o_proj = nn.Linear(projection_size, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value=None,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        if attention_mask is not None:
            if attention_mask.dim() != 2:
                attention_mask = kwargs.get("padding_mask")

            if attention_mask is not None and attention_mask.dim() != 2:
                raise ValueError(
                    "attention_mask must be a 0-1 matrix of shape [batch_size, seq_len] "
                    "(0 = padding). 3D masks are not supported here.",
                )
        use_cache = past_key_value is not None
        batch_size, q_len, _ = hidden_states.shape
        mode = "fused_recurrent" if use_cache and not self.training and q_len <= 64 else self.mode
        if self.training:
            assert mode == "chunk", "Only chunk mode is supported in training."

        cu_seqlens = kwargs.get("cu_seqlens")
        if cu_seqlens is not None and int(cu_seqlens[-1]) < q_len:
            cu_seqlens = F.pad(cu_seqlens, (0, 1), value=q_len)
        indices = None
        if attention_mask is not None and (attention_mask[:, -q_len:] == 0).any():
            indices, cu_seqlens, _ = _get_unpad_data(attention_mask[:, -q_len:])
            hidden_states = index_first_axis(
                rearrange(hidden_states, "b s ... -> (b s) ..."), indices
            ).unsqueeze(0)

        conv_state_q, conv_state_k, conv_state_v = None, None, None
        recurrent_state = None

        if past_key_value is not None and isinstance(past_key_value, Cache):
            while len(past_key_value.layers) <= self.layer_idx:
                past_key_value.layers.append(DynamicLayer())

            if past_key_value.layers[self.layer_idx].keys is not None:
                recurrent_state = past_key_value.layers[self.layer_idx].keys
                if recurrent_state.device != hidden_states.device:
                    recurrent_state = recurrent_state.to(hidden_states.device).contiguous()

            if past_key_value.layers[self.layer_idx].values is not None:
                conv_state_q, conv_state_k, conv_state_v = past_key_value.layers[
                    self.layer_idx
                ].values

        q, conv_state_q = self.q_conv1d(
            x=self.q_proj(hidden_states),
            cache=conv_state_q,
            output_final_state=use_cache,
            cu_seqlens=cu_seqlens,
        )
        k, conv_state_k = self.k_conv1d(
            x=self.k_proj(hidden_states),
            cache=conv_state_k,
            output_final_state=use_cache,
            cu_seqlens=cu_seqlens,
        )
        v, conv_state_v = self.v_conv1d(
            x=self.v_proj(hidden_states),
            cache=conv_state_v,
            output_final_state=use_cache,
            cu_seqlens=cu_seqlens,
        )

        if self.no_kda_lora:
            g = self.f_proj(hidden_states)
        else:
            g = self.f_b_proj(self.f_a_proj(hidden_states))

        beta = self.b_proj(hidden_states).float().sigmoid()

        q, k = (rearrange(x, "... (h d) -> ... h d", d=self.head_k_dim) for x in (q, k))
        v = rearrange(v, "... (h d) -> ... h d", d=self.head_dim)
        g = rearrange(g, "... (h d) -> ... h d", d=self.head_dim)

        if mode == "chunk":
            o, recurrent_state = chunk_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                safe_gate=self.safe_gate,
                lower_bound=self.lower_bound,
                cu_seqlens=cu_seqlens,
            )
        else:
            o, recurrent_state = fused_recurrent_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                lower_bound=self.lower_bound,
                cu_seqlens=cu_seqlens,
            )

        if use_cache and past_key_value is not None and isinstance(past_key_value, Cache):
            layer = past_key_value.layers[self.layer_idx]
            if not isinstance(layer, BailingKDALayerCache):
                layer = BailingKDALayerCache()
                past_key_value.layers[self.layer_idx] = layer
            layer.keys = recurrent_state
            layer.values = (conv_state_q, conv_state_k, conv_state_v)
            layer.tokens += q_len

        if self.no_kda_lora:
            g = self.g_proj(hidden_states)
        else:
            g = self.g_b_proj(self.g_a_proj(hidden_states))
        g = rearrange(g, "... (h d) -> ... h d", d=self.head_dim)
        o = self.o_norm(o, g)

        o = rearrange(o, "b t h d -> b t (h d)")
        o = self.o_proj(o)
        if indices is not None:
            o = pad_input(o.squeeze(0), indices, batch_size, q_len)

        return o, None, past_key_value


class BailingMoeV3MTPLayer(nn.Module):
    def __init__(self, config: Ling33FlashTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = BailingMoeV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.enorm = BailingMoeV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.post_attention_layernorm = BailingMoeV3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attention = BailingMoeV3MultiLatentAttention(config=config, layer_idx=layer_idx)
        self.mlp = BailingMoeV3SparseMoeBlock(config, layer_idx=layer_idx)

        self.hnorm = BailingMoeV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.final_layernorm = BailingMoeV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_embeds,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: tuple[torch.Tensor] | None = None,
        output_attentions: bool | None = False,
        output_router_logits: bool | None = False,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> tuple[torch.FloatTensor, tuple[torch.FloatTensor, torch.FloatTensor] | None]:
        input_embeds = self.enorm(input_embeds)
        hidden_states = self.hnorm(hidden_states)
        hidden_states = self.eh_proj(torch.cat([input_embeds, hidden_states], dim=-1))
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, self_attn_weights, present_key_value = self.attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            position_embeddings=position_embeddings,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if isinstance(hidden_states, tuple):
            hidden_states, router_logits = hidden_states
        else:
            router_logits = None
        hidden_states = residual + hidden_states.to(residual.device)
        hidden_states = self.final_layernorm(hidden_states)

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        if output_router_logits:
            outputs += (router_logits,)

        return outputs


class BailingAttentionResidual(nn.Module):
    """Mix sealed residual blocks and the current partial sum at each token."""

    def __init__(self, config):
        super().__init__()
        self.res_norm = BailingMoeV3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.res_proj = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, partial, blocks):
        if not blocks:
            return partial
        values = torch.stack((*blocks, partial))
        logits = self.res_proj(self.res_norm(values)).float()
        return (logits.softmax(dim=0) * values).sum(dim=0).to(partial.dtype)


class BailingMoeV3DecoderLayer(nn.Module):
    mla_cls = BailingMoeV3MultiLatentAttention

    def __init__(self, config: Ling33FlashTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.attention_layer_type = config.layers_block_type[layer_idx]
        self.use_attention_residual = config.use_attention_residual
        if self.use_attention_residual:
            if config.attn_res_split_attn_mlp:
                raise NotImplementedError(
                    "Max VL requires combined attention and MLP residual blocks"
                )
            self.attn_res_proj = BailingAttentionResidual(config)
            self.mlp_res_proj = BailingAttentionResidual(config)
            self.start_block = layer_idx % (config.attention_residual_block_size // 2) == 0

        if self.attention_layer_type == "attention":
            self.attention = self.mla_cls(config=config, layer_idx=layer_idx)
        else:
            self.attention = BailingMoeV3KimiDeltaAttention(config=config, layer_idx=layer_idx)

        self.mlp = (
            BailingMoeV3SparseMoeBlock(config, layer_idx=layer_idx)
            if (config.num_experts is not None and layer_idx >= config.first_k_dense_replace)
            else BailingMoeV3MLP(config=config, intermediate_size=config.intermediate_size)
        )
        self.input_layernorm = BailingMoeV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = BailingMoeV3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: tuple[torch.Tensor] | None = None,
        cache_position: torch.LongTensor | None = None,
        output_attentions: bool | None = False,
        output_router_logits: bool | None = False,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> tuple[torch.FloatTensor, tuple[torch.FloatTensor, torch.FloatTensor] | None]:
        """Apply the configured attention and feed-forward layers with optional attention residuals."""
        residual = hidden_states
        if self.use_attention_residual:
            blocks = kwargs.pop("residual_blocks")
            hidden_states = self.attn_res_proj(residual, blocks)
            if self.start_block:
                blocks = (*blocks, residual)
                residual = None
        hidden_states = self.input_layernorm(hidden_states)

        if self.attention_layer_type == "attention":
            hidden_states, self_attn_weights, present_key_value = self.attention(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_value,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        else:
            if attention_mask is not None:
                if attention_mask.dim() == 4 and attention_mask.shape[1] == 1:
                    attention_mask = attention_mask[:, 0, -1, :] == 0
                elif attention_mask.dim() != 2:
                    raise ValueError(f"Unsupported mask dimension: {attention_mask.shape}")
                attention_mask = attention_mask.to(torch.int32)

            hidden_states, self_attn_weights, present_key_value = self.attention(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                position_ids=position_ids,
                use_cache=use_cache,
                output_attentions=output_attentions,
                cu_seqlens=kwargs.get("cu_seq_lens_q"),
                **kwargs,
            )

        if residual is not None:
            hidden_states = residual + hidden_states

        residual = hidden_states
        if self.use_attention_residual:
            hidden_states = self.mlp_res_proj(residual, blocks)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if isinstance(hidden_states, tuple):
            hidden_states, router_logits = hidden_states
        else:
            router_logits = None
        hidden_states = residual + hidden_states.to(residual.device)

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        if output_router_logits:
            outputs += (router_logits,)

        return outputs


BAILINGMOEV3_START_DOCSTRING = r"""
    Parameters:
        config ([`Ling33FlashTextConfig`] or [`Ling33FlashConfig`]):
            Model configuration. Use [`~PreTrainedModel.from_pretrained`] to load pretrained weights.
"""


class MoeV3ModelOutputWithPast(MoeModelOutputWithPast):
    """Backbone output extended with hidden states from optional MTP layers."""

    def __init__(self, mtp_hidden_states=None, **kwargs):
        super().__init__(**kwargs)
        self.mtp_hidden_states = mtp_hidden_states


@dataclass
class BailingMoeV3VLModelOutputWithPast(ModelOutput):
    last_hidden_state: torch.FloatTensor | None = None
    past_key_values: Cache | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None
    router_logits: tuple[torch.FloatTensor] | None = None
    rope_deltas: torch.LongTensor | None = None
    mtp_hidden_states: tuple[torch.FloatTensor, ...] | None = None


@dataclass
class BailingMoeV3VLCausalLMOutputWithPast(ModelOutput):
    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    past_key_values: Cache | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None
    router_logits: tuple[torch.FloatTensor] | None = None
    rope_deltas: torch.LongTensor | None = None
    aux_loss: torch.FloatTensor | None = None


@add_start_docstrings(
    "Base class for BailingMoE V3.3 pretrained models.",
    BAILINGMOEV3_START_DOCSTRING,
)
class BailingMoeV3PreTrainedModel(PreTrainedModel):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        # Transformers 4 validates each entry as a single path component.
        text = getattr(config, "text_config", config)
        fp32 = []
        if text.num_experts and text.first_k_dense_replace < text.num_hidden_layers:
            # In v5 a bare "gate" also matches the BF16 CSA wk_gate projection.
            router = "gate" if transformers_version.startswith("4.") else "mlp.gate.weight"
            fp32.extend([router, "expert_bias"])
        if text.linear_layer_ids:
            fp32.extend(["A_log", "dt_bias"])
        self._keep_in_fp32_modules_strict = self._keep_in_fp32_modules_strict or fp32 or None

    config_class = Ling33FlashConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules: ClassVar[list[str]] = ["BailingMoeV3DecoderLayer", "Qwen3VLMoeVisionBlock"]
    _skip_keys_device_placement = "past_key_values"
    # MLA calls eager_attention_forward and requires an explicit causal mask.
    _supports_flash_attn_2 = False
    _supports_sdpa = False
    _supports_cache_class = True

    def _init_weights(self, module):
        if hasattr(self.config, "initializer_range"):
            std = self.config.initializer_range
        else:
            std = getattr(self.config.get_text_config(), "initializer_range", 0.02)
        # Transformers 5 may initialize missing parameters after loading.
        # Use its guarded initializers so loaded checkpoint tensors are preserved.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            init.normal_(module.weight, mean=0.0, std=std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                init.zeros_(module.bias)
            if (
                isinstance(module, nn.Embedding)
                and module.padding_idx is not None
                and not getattr(module.weight, "_is_hf_initialized", False)
            ):
                init.zeros_(module.weight[module.padding_idx])


BAILINGMOEV3_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Token indices. Provide exactly one of `input_ids` and `inputs_embeds`.
        attention_mask (`torch.Tensor`, *optional*):
            Padding mask with 1 for visible tokens and 0 for padding, or a prepared 4D attention mask.
        position_ids (`torch.LongTensor`, *optional*):
            Text positions or three axes of multimodal positions (time, height, width).
            A fourth axis, when present, precedes the three rotary axes and holds text positions.
        past_key_values ([`Cache`], *optional*):
            Attention and recurrent states from previous decoding steps.
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Input embeddings, including any projected visual features.
        cache_position (`torch.LongTensor`, *optional*):
            Positions of the current tokens in the cache.
        use_cache (`bool`, *optional*):
            Whether to cache states for subsequent decoding steps.
        output_attentions (`bool`, *optional*):
            Whether to return attention weights where available.
        output_hidden_states (`bool`, *optional*):
            Whether to return intermediate hidden states.
        output_router_logits (`bool`, *optional*):
            Whether to return expert routing logits.
        return_dict (`bool`, *optional*):
            Whether to return a structured model output.
        output_mtp_hidden_states (`bool`, *optional*):
            Whether to run the multi-token prediction layers and return their hidden states.
        mtp_input_ids (`torch.LongTensor`, *optional*):
            Token indices for multi-token prediction when the decoder receives input embeddings.
"""


@add_start_docstrings(
    "BailingMoE V3.3 text decoder without a language modeling head.",
    BAILINGMOEV3_START_DOCSTRING,
)
class BailingMoeV3Model(BailingMoeV3PreTrainedModel):
    config_class = Ling33FlashTextConfig
    decoder_layer_cls = BailingMoeV3DecoderLayer

    def __init__(self, config: Ling33FlashTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.num_nextn_predict_layers = config.num_nextn_predict_layers

        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        layers = []
        for layer_idx in range(config.num_hidden_layers + config.num_nextn_predict_layers):
            layer_cls = (
                self.decoder_layer_cls
                if layer_idx < config.num_hidden_layers
                else BailingMoeV3MTPLayer
            )
            layers.append(layer_cls(config, layer_idx))
        self.layers = nn.ModuleList(layers)
        if config.use_attention_residual:
            self.final_res_proj = BailingAttentionResidual(config)

        self._use_sdpa = config._attn_implementation == "sdpa"
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"
        self.norm = BailingMoeV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = BailingMoeV3VLRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.word_embeddings

    def set_input_embeddings(self, value):
        self.word_embeddings = value

    @add_start_docstrings(BAILINGMOEV3_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        return_dict: bool | None = None,
        output_mtp_hidden_states: bool = False,
        mtp_input_ids: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple | MoeV3ModelOutputWithPast:
        output_attentions = (
            output_attentions if output_attentions is not None else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        output_router_logits = (
            output_router_logits
            if output_router_logits is not None
            else self.config.output_router_logits
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        seq_length = inputs_embeds.shape[1]

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        # KDA caches recurrent state, so only MLA layers track the token count.
        mla_layers = self.config.full_attention_layer_ids
        past_seen_tokens = (
            past_key_values.get_seq_length(layer_idx=mla_layers[0])
            if past_key_values is not None and mla_layers
            else 0
        )
        if cache_position is None:
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        # The optional text axis precedes the three rotary axes and is used for masking.
        text_position_ids = None
        if position_ids is not None and position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        elif position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if self._use_flash_attention_2:
            attention_mask = (
                attention_mask if (attention_mask is not None and 0 in attention_mask) else None
            )
        else:
            attention_mask = _eager_causal_mask(
                attention_mask,
                None,
                seq_length,
                past_seen_tokens + seq_length,
                inputs_embeds.dtype,
                inputs_embeds.device,
            )

        hidden_states = inputs_embeds

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        all_router_logits = () if output_router_logits else None
        next_decoder_cache = None

        main_layers = (
            self.layers[: -self.num_nextn_predict_layers]
            if self.num_nextn_predict_layers > 0
            else self.layers
        )
        mtp_layers = (
            self.layers[-self.num_nextn_predict_layers :]
            if self.num_nextn_predict_layers > 0
            else None
        )

        residual_blocks = ()
        if self.config.use_attention_residual and self.gradient_checkpointing and self.training:
            raise NotImplementedError(
                "AttnRes gradient checkpointing is not supported for HF inference"
            )
        for decoder_layer in main_layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    text_position_ids if text_position_ids is not None else position_ids,
                    past_key_values,
                    cache_position,
                    output_attentions,
                    output_router_logits,
                    use_cache,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=text_position_ids
                    if text_position_ids is not None
                    else position_ids,
                    past_key_value=past_key_values,
                    cache_position=cache_position,
                    output_attentions=output_attentions,
                    output_router_logits=output_router_logits,
                    use_cache=use_cache,
                    position_embeddings=position_embeddings,
                    residual_blocks=residual_blocks,
                )
            if self.config.use_attention_residual and decoder_layer.start_block:
                residual_blocks = (*residual_blocks, hidden_states)
            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

            if output_router_logits and layer_outputs[-1] is not None:
                all_router_logits += (layer_outputs[-1],)

        if self.config.use_attention_residual:
            hidden_states = self.final_res_proj(hidden_states, residual_blocks)
        hidden_states = self.norm(hidden_states)
        main_hidden_states = hidden_states

        if output_hidden_states:
            all_hidden_states += (main_hidden_states,)

        mtp_hidden_states = None

        # Auxiliary MTP layers execute only when requested and never update the main cache.
        if mtp_layers and output_mtp_hidden_states:
            # MTP needs token IDs even when visual features have replaced placeholder embeddings.
            if mtp_input_ids is None:
                mtp_input_ids = input_ids
            if mtp_input_ids is None:
                raise ValueError(
                    "input_ids or mtp_input_ids are required when MTP layers are enabled"
                )
            for decoder_layer in mtp_layers:
                mtp_input_ids, _ = roll_tensor(mtp_input_ids, shifts=-1, dims=-1)
                mtp_inputs_embeds = self.word_embeddings(mtp_input_ids)

                if self.gradient_checkpointing and self.training:
                    layer_outputs = self._gradient_checkpointing_func(
                        decoder_layer.__call__,
                        mtp_inputs_embeds,
                        hidden_states,
                        attention_mask,
                        text_position_ids if text_position_ids is not None else position_ids,
                        None,
                        output_attentions,
                        output_router_logits,
                        False,
                        position_embeddings,
                    )
                else:
                    layer_outputs = decoder_layer(
                        mtp_inputs_embeds,
                        hidden_states,
                        attention_mask=attention_mask,
                        position_ids=text_position_ids
                        if text_position_ids is not None
                        else position_ids,
                        past_key_value=None,
                        output_attentions=output_attentions,
                        output_router_logits=output_router_logits,
                        use_cache=False,
                        position_embeddings=position_embeddings,
                    )
                if mtp_hidden_states is None:
                    mtp_hidden_states = []
                hidden_states = layer_outputs[0]
                mtp_hidden_states.append(hidden_states)

                if output_hidden_states:
                    all_hidden_states += (hidden_states,)

                if output_attentions:
                    all_self_attns += (layer_outputs[1],)

                if output_router_logits and layer_outputs[-1] is not None:
                    all_router_logits += (layer_outputs[-1],)

        next_cache = None
        if use_cache:
            next_cache = next_decoder_cache
        if not return_dict:
            return tuple(
                v
                for v in [
                    main_hidden_states,
                    next_cache,
                    all_hidden_states,
                    all_self_attns,
                    all_router_logits,
                ]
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


class BailingMoeV3VLModel(BailingMoeV3Model):
    """Attach the vision encoder directly to the decoder to preserve checkpoint parameter names."""

    vision_cls = BailingMoeV3VLVisionModel

    def __init__(self, config: Ling33FlashConfig):
        super().__init__(config.text_config)
        self._vl_config = config
        self.visual = self.vision_cls._from_config(config.vision_config)
        self.rope_deltas = None

    def get_vision_position_ids(
        self,
        start_position: int,
        grid_thw,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: int = 1,
        device=None,
    ):
        """Compute 3D positional indices (T, H, W) for vision tokens from a single image/video."""
        llm_grid_t = grid_thw[0].item() // temp_merge_size
        llm_grid_h = grid_thw[1].item() // spatial_merge_size
        llm_grid_w = grid_thw[2].item() // spatial_merge_size

        image_seq_length = llm_grid_h * llm_grid_w * llm_grid_t
        position_width = torch.arange(
            start_position, start_position + llm_grid_w, device=device
        ).repeat(llm_grid_h * llm_grid_t)
        position_height = torch.arange(
            start_position, start_position + llm_grid_h, device=device
        ).repeat_interleave(llm_grid_w * llm_grid_t)
        position_temporal = torch.full(
            (image_seq_length,), start_position, device=device, dtype=torch.long
        )
        position_temporal = position_temporal * time_interval
        vision_position_ids = torch.stack(
            [position_temporal, position_height, position_width], dim=0
        )

        return vision_position_ids

    def get_rope_index(
        self,
        input_ids: torch.LongTensor,
        mm_token_type_ids: torch.IntTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute temporal and spatial positions from visual token boundaries and grid sizes."""
        spatial_merge_size = self._vl_config.vision_config.spatial_merge_size
        text_config = self._vl_config.text_config
        image_patch_id = self._vl_config.image_token_id
        video_patch_id = self._vl_config.video_token_id
        image_start_token_id = self._vl_config.vision_start_token_id
        video_start_token_id = self._vl_config.video_start_token_id
        use_interleaved_frame_timestamp = getattr(
            text_config, "use_interleaved_frame_timestamp", False
        )

        # Interleaved videos use a separate visual segment for each frame.
        if video_grid_thw is not None and use_interleaved_frame_timestamp:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw = video_grid_thw.clone()
            video_grid_thw[:, 0] = 1

        batch_size, seq_len = input_ids.shape
        position_ids = torch.zeros(
            3, batch_size, seq_len, dtype=input_ids.dtype, device=input_ids.device
        )
        mrope_position_deltas = []
        # The processor concatenates image and video grids across the whole batch.
        image_index = 0
        video_index = 0

        for batch_idx, current_input_ids in enumerate(input_ids):
            if attention_mask is not None:
                valid_mask = attention_mask[batch_idx].bool()
                current_input_ids = current_input_ids[valid_mask]
            else:
                valid_mask = None

            device = current_input_ids.device
            input_tokens = current_input_ids.tolist()
            llm_pos_ids_list = []

            image_nums = 0
            if image_grid_thw is not None and image_start_token_id is not None:
                image_start_indices = torch.argwhere(
                    current_input_ids == image_start_token_id
                ).flatten()
                if image_start_indices.numel() > 0:
                    image_start_indices = image_start_indices[
                        image_start_indices + 1 < current_input_ids.numel()
                    ]
                    vision_tokens = current_input_ids[image_start_indices + 1]
                    image_nums = int((vision_tokens == image_patch_id).sum().item())

            video_nums = 0
            if video_grid_thw is not None:
                start_id = (
                    image_start_token_id
                    if use_interleaved_frame_timestamp
                    else video_start_token_id
                )
                if start_id is not None:
                    video_start_indices = torch.argwhere(current_input_ids == start_id).flatten()
                    if video_start_indices.numel() > 0:
                        video_start_indices = video_start_indices[
                            video_start_indices + 1 < current_input_ids.numel()
                        ]
                        vision_tokens = current_input_ids[video_start_indices + 1]
                        video_nums = int((vision_tokens == video_patch_id).sum().item())

            st = 0
            remain_images, remain_videos = image_nums, video_nums
            for _ in range(image_nums + video_nums):
                if remain_images > 0 and image_patch_id in input_tokens[st:]:
                    ed_image = input_tokens.index(image_patch_id, st)
                else:
                    ed_image = len(input_tokens) + 1
                if remain_videos > 0 and video_patch_id in input_tokens[st:]:
                    ed_video = input_tokens.index(video_patch_id, st)
                else:
                    ed_video = len(input_tokens) + 1

                if ed_image < ed_video:
                    if image_grid_thw is None or image_index >= image_grid_thw.shape[0]:
                        raise ValueError("Not enough image_grid_thw entries for image patch tokens")
                    t, h, w = image_grid_thw[image_index]
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image
                else:
                    if video_grid_thw is None or video_index >= video_grid_thw.shape[0]:
                        raise ValueError("Not enough video_grid_thw entries for video patch tokens")
                    t, h, w = video_grid_thw[video_index]
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video

                llm_grid_t = int(t.item() if isinstance(t, torch.Tensor) else t)
                llm_grid_h = (
                    int(h.item() if isinstance(h, torch.Tensor) else h) // spatial_merge_size
                )
                llm_grid_w = (
                    int(w.item() if isinstance(w, torch.Tensor) else w) // spatial_merge_size
                )
                text_len = ed - st

                st_idx = llm_pos_ids_list[-1][0].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                if text_len > 0:
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=device, dtype=torch.float32)
                        .view(1, -1)
                        .expand(3, -1)
                        + st_idx
                    )

                # Center the spatial coordinates on each frame's temporal position.
                t_index = (
                    torch.arange(llm_grid_t, device=device, dtype=torch.float32)
                    .view(-1, 1)
                    .expand(-1, llm_grid_h * llm_grid_w)
                    .flatten()
                    * 2.0
                    + text_len
                    + st_idx
                )
                h_index = (
                    torch.arange(llm_grid_h, device=device, dtype=torch.float32)
                    .view(1, -1, 1)
                    .expand(llm_grid_t, -1, llm_grid_w)
                    .flatten()
                    - (llm_grid_h - 1) // 2
                    + t_index
                )
                w_index = (
                    torch.arange(llm_grid_w, device=device, dtype=torch.float32)
                    .view(1, 1, -1)
                    .expand(llm_grid_t, llm_grid_h, -1)
                    .flatten()
                    - (llm_grid_w - 1) // 2
                    + t_index
                )
                llm_pos_ids_list.append(torch.stack([t_index, h_index, w_index]))
                st = ed + llm_grid_t * llm_grid_h * llm_grid_w

            if st < len(input_tokens):
                st_idx = llm_pos_ids_list[-1][0].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                text_len = len(input_tokens) - st
                llm_pos_ids_list.append(
                    torch.arange(text_len, device=device, dtype=torch.float32)
                    .view(1, -1)
                    .expand(3, -1)
                    + st_idx
                )

            if len(llm_pos_ids_list) == 0:
                llm_positions = (
                    torch.arange(len(input_tokens), device=device, dtype=torch.float32)
                    .view(1, -1)
                    .expand(3, -1)
                )
            else:
                llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)

            llm_positions = llm_positions.to(dtype=position_ids.dtype, device=position_ids.device)
            if valid_mask is not None:
                position_ids[:, batch_idx, valid_mask] = llm_positions
            else:
                position_ids[:, batch_idx, : llm_positions.shape[1]] = llm_positions
            mrope_position_deltas.append(llm_positions[0].max() + 1 - len(current_input_ids))

        mrope_position_deltas = (
            torch.stack(mrope_position_deltas).to(device=input_ids.device).unsqueeze(1)
        )
        return position_ids, mrope_position_deltas

    def compute_3d_position_ids(
        self,
        input_ids,
        inputs_embeds,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        past_key_values=None,
        mm_token_type_ids=None,
    ):
        past_key_values_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        has_multimodal = image_grid_thw is not None or video_grid_thw is not None
        can_compute_mrope = input_ids is not None and has_multimodal

        if can_compute_mrope and (self.rope_deltas is None or past_key_values_length == 0):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )
            self.rope_deltas = rope_deltas
        elif self.rope_deltas is not None and past_key_values_length > 0:
            batch_size, seq_length, _ = inputs_embeds.shape
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
                position_ids = (
                    position_ids[:, -seq_length:]
                    .reshape(1, batch_size, -1)
                    .expand(3, -1, -1)
                    .to(inputs_embeds.device)
                )
            else:
                position_ids = torch.arange(
                    past_key_values_length, past_key_values_length + seq_length
                )
                position_ids = (
                    position_ids.view(1, 1, -1).expand(3, batch_size, -1).to(inputs_embeds.device)
                )
            delta = self.rope_deltas.repeat_interleave(
                batch_size // self.rope_deltas.shape[0], dim=0
            )
            position_ids = position_ids + delta.to(device=inputs_embeds.device)
        else:
            self.rope_deltas = None
            position_ids = None
        return position_ids

    def get_image_features(self, pixel_values, image_grid_thw, projector=None, **kwargs):
        """Run vision encoder, optionally project, and split outputs by image."""
        pixel_values = pixel_values.type(self.visual.dtype)
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw, **kwargs)
        if projector is not None:
            vision_out_dim = (
                getattr(projector[0], "in_features", None)
                if isinstance(projector, nn.Sequential)
                else None
            )
            if vision_out_dim is not None and image_embeds.shape[-1] != vision_out_dim:
                if image_embeds.shape[-1] < vision_out_dim:
                    raise ValueError(
                        f"Vision embedding dim {image_embeds.shape[-1]} is smaller than projector input dim {vision_out_dim}"
                    )
                image_embeds = image_embeds[..., :vision_out_dim]
            image_embeds = projector(image_embeds)
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)
        return image_embeds

    def get_video_features(self, pixel_values_videos, video_grid_thw, projector=None, **kwargs):
        """Run vision encoder for video (same as images)."""
        return self.get_image_features(
            pixel_values_videos, video_grid_thw, projector=projector, **kwargs
        )

    def get_placeholder_mask(
        self, input_ids, inputs_embeds, image_features=None, video_features=None
    ):
        """Find image/video placeholder token positions in the input."""
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.tensor(
                    self._vl_config.image_token_id, dtype=torch.long, device=inputs_embeds.device
                )
            )
            special_image_mask = special_image_mask.all(-1)
            special_video_mask = inputs_embeds == self.get_input_embeddings()(
                torch.tensor(
                    self._vl_config.video_token_id, dtype=torch.long, device=inputs_embeds.device
                )
            )
            special_video_mask = special_video_mask.all(-1)
        else:
            special_image_mask = input_ids == self._vl_config.image_token_id
            special_video_mask = input_ids == self._vl_config.video_token_id

        special_image_mask = (
            special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        )
        special_video_mask = (
            special_video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        )
        return special_image_mask, special_video_mask

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        projector: nn.Module | None = None,
        mtp_input_ids: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple | BailingMoeV3VLModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            image_embeds = self.get_image_features(
                pixel_values, image_grid_thw, projector=projector
            )
            image_embeds_cat = torch.cat(image_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds, image_features=image_embeds_cat
            )
            expected = int(image_embeds_cat.numel())
            actual = int(image_mask.sum().item())
            if actual != expected:
                raise ValueError(
                    f"Image placeholder token count mismatch before scatter: expected {expected} values "
                    f"from image embeddings, but found {actual} masked input values "
                    f"({expected // inputs_embeds.shape[-1]} vs {actual // inputs_embeds.shape[-1]} tokens)."
                )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds_cat)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(
                pixel_values_videos, video_grid_thw, projector=projector
            )
            video_embeds_cat = torch.cat(video_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds, video_features=video_embeds_cat
            )
            expected = int(video_embeds_cat.numel())
            actual = int(video_mask.sum().item())
            if actual != expected:
                raise ValueError(
                    f"Video placeholder token count mismatch before scatter: expected {expected} values "
                    f"from video embeddings, but found {actual} masked input values "
                    f"({expected // inputs_embeds.shape[-1]} vs {actual // inputs_embeds.shape[-1]} tokens)."
                )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds_cat)

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        outputs = super().forward(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            mtp_input_ids=input_ids if mtp_input_ids is None else mtp_input_ids,
            **kwargs,
        )

        return BailingMoeV3VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            rope_deltas=self.rope_deltas,
            mtp_hidden_states=outputs.mtp_hidden_states,
        )


class BailingMoeV3VLForConditionalGeneration(BailingMoeV3PreTrainedModel, GenerationMixin):
    """BailingMoE V3.3 with a vision projector and a language modeling head."""

    model_cls = BailingMoeV3VLModel
    _tied_weights_keys: ClassVar[dict[str, str]] = {
        "lm_head.weight": "model.word_embeddings.weight"
    }
    accepts_loss_kwargs = False

    def __init__(self, config: Ling33FlashConfig, **kwargs):
        super().__init__(config, **kwargs)
        self.model = self.model_cls(config)
        if getattr(config.vision_config, "disable_merger_proj", False):
            vision_out_dim = config.vision_config.hidden_size * (
                config.vision_config.spatial_merge_size**2
            )
        else:
            vision_out_dim = config.vision_config.out_hidden_size
        self.vision_out_dim = vision_out_dim
        self.linear_proj = nn.Sequential(
            nn.Linear(vision_out_dim, config.text_config.hidden_size, bias=True),
            nn.GELU(),
            nn.Linear(config.text_config.hidden_size, config.text_config.hidden_size, bias=True),
        )
        self.lm_head = nn.Linear(
            config.text_config.hidden_size, config.text_config.vocab_size, bias=False
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        return self.model.get_image_features(
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            projector=self.linear_proj,
            **kwargs,
        )

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        return self.model.get_video_features(
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            projector=self.linear_proj,
            **kwargs,
        )

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ) -> tuple | BailingMoeV3VLCausalLMOutputWithPast:
        return_dict = kwargs.pop("return_dict", self.config.use_return_dict)
        kwargs.pop("output_mtp_hidden_states", None)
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
            return_dict=True,
            output_mtp_hidden_states=False,
            **kwargs,
        )

        hidden_states = outputs[0]

        slice_indices = (
            slice(None)
            if labels is not None
            else (
                slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            )
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
                **kwargs,
            )

        result = BailingMoeV3VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            rope_deltas=outputs.rope_deltas,
        )
        return result if return_dict else result.to_tuple()

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        is_first_iteration=False,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            use_cache=use_cache,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

        # Transformers 4.x creates text-only positions inside the parent
        # method. Let VL forward compute M-RoPE from the grids in that case.
        if position_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
            model_inputs["position_ids"] = None

        # An empty cache is still prefill, even without is_first_iteration.
        if use_cache and past_key_values is not None and past_key_values.get_seq_length() > 0:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None

        return model_inputs

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        text_positions = super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)

        past_length = 0
        if (cache := model_kwargs.get("past_key_values")) is not None:
            past_length = cache.get_seq_length()
        if past_length != 0 and self.model.rope_deltas is not None:
            position_ids = text_positions[None, ...] + self.model.rope_deltas
            return position_ids

        if "input_ids" in model_kwargs and model_kwargs["input_ids"].shape[1] > 0:
            inputs_tensor = model_kwargs["input_ids"]

        is_input_ids = len(inputs_tensor.shape) == 2 and inputs_tensor.dtype in [
            torch.int,
            torch.long,
        ]
        if is_input_ids and (
            model_kwargs.get("image_grid_thw") is not None
            or model_kwargs.get("video_grid_thw") is not None
        ):
            model_kwargs_for_rope = {k: v for k, v in model_kwargs.items() if k != "input_ids"}
            vision_positions, rope_deltas = self.model.get_rope_index(
                inputs_tensor, **model_kwargs_for_rope
            )
            self.model.rope_deltas = rope_deltas
        else:
            vision_positions = text_positions.unsqueeze(0).expand(3, -1, -1)
            self.model.rope_deltas = torch.zeros(
                inputs_tensor.shape[0], 1, dtype=torch.long, device=inputs_tensor.device
            )

        # Concatenate [text_pos, T, H, W] -> [4, bs, seq_len]
        text_positions = text_positions[None, ...]
        position_ids = torch.cat([text_positions, vision_positions], dim=0)

        return position_ids

    def _get_image_nums_and_video_nums(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Count image blocks, video frame blocks, and whole-video blocks."""
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id
        video_start_token_id = getattr(self.config, "video_start_token_id", None)

        if inputs_embeds is not None:

            def token_mask(token_id):
                embedding = self.get_input_embeddings()(
                    torch.tensor(token_id, dtype=torch.long, device=inputs_embeds.device)
                )
                return (inputs_embeds == embedding)[..., 0]
        else:

            def token_mask(token_id):
                return input_ids == token_id

        vision_first_mask = torch.roll(token_mask(vision_start_token_id), shifts=1, dims=1)
        video_mask = token_mask(video_token_id)
        image_nums = torch.sum(vision_first_mask & token_mask(image_token_id), dim=1)
        video_nums = torch.sum(vision_first_mask & video_mask, dim=1)
        whole_video_nums = torch.zeros_like(video_nums)
        if video_start_token_id is not None and video_start_token_id != vision_start_token_id:
            video_start_mask = token_mask(video_start_token_id)
            whole_video_nums = (video_start_mask[:, :-1] & video_mask[:, 1:]).sum(dim=1)
            # Preserve frame counting for inputs that already use visual frame blocks.
            whole_video_nums = torch.where(video_nums == 0, whole_video_nums, 0)

        return image_nums, video_nums, whole_video_nums

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: torch.LongTensor | None = None,
        **model_kwargs,
    ) -> tuple[torch.LongTensor, dict]:
        if expand_size == 1:
            return input_ids, model_kwargs

        visual_keys = ["pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"]

        def _expand_dict_for_generation_visual(dict_to_expand):
            image_grid_thw = model_kwargs.get("image_grid_thw", None)
            video_grid_thw = model_kwargs.get("video_grid_thw", None)
            image_nums, video_nums, whole_video_nums = self._get_image_nums_and_video_nums(
                input_ids, inputs_embeds=model_kwargs.get("inputs_embeds", None)
            )

            if video_grid_thw is not None:
                cumulative_frame_counts = torch.cumsum(video_grid_thw[:, 0], dim=0)
                if whole_video_nums.any():
                    # Whole-video blocks consume one grid row each. Frame blocks
                    # consume rows according to the temporal sizes in the grid.
                    frame_offsets = [0, *cumulative_frame_counts.tolist()]
                    first_row = 0
                    row_counts = []
                    for frame_count, whole_count in zip(
                        video_nums.tolist(), whole_video_nums.tolist()
                    ):
                        next_row = (
                            first_row + whole_count
                            if whole_count
                            else bisect_left(
                                frame_offsets, frame_offsets[first_row] + frame_count, lo=first_row
                            )
                        )
                        row_counts.append(next_row - first_row)
                        first_row = next_row
                    video_nums = video_nums.new_tensor(row_counts)
                else:
                    cumulative_token_video_counts = torch.cumsum(video_nums, dim=0)
                    video_boundary_indices = torch.searchsorted(
                        cumulative_frame_counts, cumulative_token_video_counts
                    )
                    video_nums = torch.diff(
                        torch.cat([-video_boundary_indices.new_ones(1), video_boundary_indices])
                    )

            def _repeat_interleave_samples(x, lengths, repeat_times):
                samples = torch.split(x, lengths)
                repeat_args = [repeat_times] + [1] * (x.dim() - 1)
                result = torch.cat([sample.repeat(*repeat_args) for sample in samples], dim=0)
                return result

            for key in dict_to_expand:
                if key == "pixel_values":
                    samples = torch.split(image_grid_thw, list(image_nums))
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "image_grid_thw":
                    lengths = list(image_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "pixel_values_videos":
                    samples = torch.split(video_grid_thw, list(video_nums))
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "video_grid_thw":
                    lengths = list(video_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
            return dict_to_expand

        def _expand_dict_for_generation(dict_to_expand):
            for key in dict_to_expand:
                if key == "position_ids" and dict_to_expand[key].ndim == 3:
                    dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=1)
                elif (
                    dict_to_expand[key] is not None
                    and isinstance(dict_to_expand[key], torch.Tensor)
                    and key not in visual_keys
                ):
                    dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=0)
            return dict_to_expand

        model_kwargs = _expand_dict_for_generation_visual(model_kwargs)

        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        model_kwargs = _expand_dict_for_generation(model_kwargs)

        if is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                raise ValueError(
                    "If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined."
                )
            model_kwargs["encoder_outputs"] = _expand_dict_for_generation(
                model_kwargs["encoder_outputs"]
            )

        return input_ids, model_kwargs
