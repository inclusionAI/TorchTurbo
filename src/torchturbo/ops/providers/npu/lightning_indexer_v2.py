"""CANN TND Lightning Indexer with optional candidate block selection."""

from __future__ import annotations

from inspect import signature
from typing import Any

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


def _tnd_indexer_options(
    cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
    cmp_residual_k: torch.Tensor | None, cmp_ratio: int,
) -> dict[str, Any]:
    # Selection and KL align each local query span to the end of its sample's key prefix.
    return {
        "cu_seqlens_q": cu_seqlens_q, "cu_seqlens_k": cu_seqlens_k,
        "cmp_residual_k": cmp_residual_k, "cmp_ratio": cmp_ratio,
        "layout_q": "TND", "layout_k": "TND", "mask_mode": 3,
    }


@register_op(
    op_name="lightning_indexer_v2",
    impl_name="npu_lightning_indexer_v2",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuLightningIndexerV2(OpImpl):
    @staticmethod
    def validate_packed_layout(
        *, dtype: torch.dtype, head_dim: int, topk: int, candidate_topk_blocks: int | None, candidate_block_size: int,
    ) -> None:
        if dtype != torch.bfloat16:
            raise ValueError("CANN Lightning Indexer requires BF16.")
        if head_dim != 128:
            raise ValueError(f"CANN Lightning Indexer requires index_head_dim=128, got {head_dim}.")
        if candidate_topk_blocks is None:
            return
        if not 0 < candidate_topk_blocks <= 2048 or candidate_topk_blocks % 64:
            raise ValueError("CANN candidate_topk_blocks must be a multiple of 64 in [64, 2048].")
        if not 0 < topk <= 2048:
            raise ValueError("CANN candidate mode requires index_topk in [1, 2048].")
        if candidate_block_size not in (2, 4, 8, 16, 32, 64):
            raise ValueError("CANN candidate_block_size must be a power of two in [2, 64].")

    def available(self) -> bool:
        try:
            from cann_ops_transformer import lightning_indexer_v2

            signature(lightning_indexer_v2.lightning_indexer).bind_partial(
                candidate_topk_blocks=None, candidate_block_size=None,
            )
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return False
        return True

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int, *,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        cmp_residual_k: torch.Tensor | None, cmp_ratio: int,
        candidate_topk_blocks: int | None = None, candidate_block_size: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from cann_ops_transformer import lightning_indexer_v2

        options = _tnd_indexer_options(cu_seqlens_q, cu_seqlens_k, cmp_residual_k, cmp_ratio)
        options["max_seqlen_q"] = -1
        if candidate_topk_blocks is None:
            indices, _ = lightning_indexer_v2.lightning_indexer(
                query.bfloat16(), key.bfloat16(), weights, topk, return_value=0, **options,
            )
            return indices, None
        indices, _, pool, _ = lightning_indexer_v2.lightning_indexer(
            query.bfloat16(), key.bfloat16(), weights, topk, candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size, **options,
        )
        return indices, pool.contiguous()
