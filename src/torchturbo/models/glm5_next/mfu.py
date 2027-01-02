"""Theoretical forward FLOPs for GLM-5.3-Flash (two FLOPs per multiply-add).

Counts KDA projections/convolution/recurrent state work, MLA sparse scores,
k-pool indexers, activated MoE experts, dense MLPs, mHC, the LM head and
the image/video encoder.
Sparse scores use a selected-key upper bound, not dense SDPA implementation
work. Norms, activations, routing/top-k selection and communication are omitted.
"""

from __future__ import annotations

from ...engine.metrics import op_flops as flops
from ...engine.metrics.flops import BaseModelFlops, Component

from .configuration_glm5_next import Glm5NextConfig


class Glm5NextFlops(BaseModelFlops):
    """Forward work for the packed decoder and optional vision encoder."""

    def vision_components(self) -> list[Component]:
        """Count the vision tower only, as merged tokens are in the packed sequence."""
        grids = list(self.profile.image_grid_thw or [])
        grids.extend(self.profile.video_grid_thw or [])
        if not grids:
            return []

        vc = self.config.vision_config
        hidden = vc.hidden_size
        out_hidden = vc.out_hidden_size
        patch = vc.patch_size
        temporal = vc.temporal_patch_size
        merge = vc.spatial_merge_size
        num_patches = sum(t * h * w for t, h, w in grids)
        num_merged = num_patches // merge**2

        patch_embed = flops.conv3d_flops(
            num_patches, vc.in_channels, hidden,
            temporal, patch, patch, temporal, patch, patch,
        )
        # Each temporal slice attends independently over its spatial patches.
        attention = sum(
            flops.vit_attention_flops(t, h * w, hidden, vc.num_heads)
            for t, h, w in grids
        )
        mlp = flops.gated_mlp_flops(1, num_patches, hidden, vc.intermediate_size)
        encoder = vc.depth * (attention + mlp)

        downsample = flops.conv2d_flops(
            num_merged, hidden, out_hidden, merge, merge, merge, merge,
        )
        merger = flops.linear_flops(num_merged, out_hidden, out_hidden)
        merger += flops.gated_mlp_flops(
            1, num_merged, out_hidden, vc.projection_intermediate_size,
        )
        return [
            Component(
                f"vision encoder ({vc.depth} blocks, {len(grids)} items)",
                patch_embed + encoder + downsample + merger,
                note=f"patches={num_patches}, merged_tokens={num_merged}",
            )
        ]

    def components(self) -> list[Component]:
        """Count each packed segment once and add any image/video encoding work."""
        c = self.config.text_config if isinstance(self.config, Glm5NextConfig) else self.config
        seq_segments = self.profile.seq_segments or [self.profile.seq_length]
        tokens = sum(seq_segments)
        h = c.hidden_size
        heads = c.num_attention_heads
        qdim, vdim = c.qk_head_dim, c.v_head_dim
        linear_heads, dim = c.linear_num_heads, c.linear_head_dim
        width = linear_heads * dim
        n_linear = c.layer_types.count("linear_attention")
        n_sparse = c.layer_types.count("full_attention")
        n_indexers = sum(
            attn == "full_attention" and indexer == "full"
            for attn, indexer in zip(c.layer_types, c.indexer_types)
        )
        n_moe = c.mlp_layer_types.count("sparse")
        n_dense = c.num_hidden_layers - n_moe

        # Q/K/V/output plus the forget gate, output gate and beta projection.
        kda_proj = 2 * tokens * (
            4 * h * width + 2 * (h * dim + dim * width) + h * linear_heads
        )
        kda_conv = 6 * tokens * width * c.linear_conv_kernel_dim
        # State decay (1), K/state read (2), rank-one update (2), Q read (2).
        kda_state = 7 * tokens * linear_heads * dim * dim

        mla_proj = 2 * tokens * (
            h * c.q_lora_rank + c.q_lora_rank * heads * qdim
            + h * c.kv_lora_rank + c.kv_lora_rank * heads * (qdim + vdim)
            + heads * vdim * h
        )
        selected_keys = c.index_topk + (
            c.index_kpool - 1 if c.index_kpool_always_select_tail else 0
        )
        sparse_pairs = sum(s * min(s, selected_keys) for s in seq_segments)
        mla_scores = 2 * heads * (qdim + vdim) * sparse_pairs

        # The indexer runs only on full-indexer layers. It is frozen in SFT.
        index_proj = 2 * tokens * (
            c.q_lora_rank * c.index_n_heads * c.index_head_dim
            + 2 * h * c.index_head_dim + h * c.index_n_heads
        )
        pool_pairs = sum(s * (s // c.index_kpool) for s in seq_segments)
        index_scores = 2 * c.index_n_heads * (c.index_head_dim + 1) * pool_pairs
        moe = (
            6 * tokens * h * c.moe_intermediate_size
            * (c.num_experts_per_tok + c.n_shared_experts)
            + 2 * tokens * h * c.n_routed_experts
        )
        hc = c.hc_mult
        # Two coefficient projections and two HC residual-mixing matmuls.
        mhc = 4 * tokens * (hc * h * (2 * hc + hc * hc) + hc * hc * h)
        counts = {
            "kda/projections": kda_proj * n_linear,
            "kda/convolution": kda_conv * n_linear,
            "kda/state": kda_state * n_linear,
            "mla/projections": mla_proj * n_sparse,
            "mla/sparse_scores": mla_scores * n_sparse,
            "indexer": (index_proj + index_scores) * n_indexers,
            "ffn/moe": moe * n_moe,
            "ffn/dense": 6 * tokens * h * c.intermediate_size * n_dense,
            "mhc": mhc * c.num_hidden_layers,
            "lm_head": 2 * tokens * h * c.vocab_size,
        }

        components = [Component(name, count) for name, count in counts.items()]
        components.extend(self.vision_components())
        return components
