"""CANN TND Lightning Indexer with optional candidate block selection."""

from __future__ import annotations

from inspect import signature
from typing import Any

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="lightning_indexer_v2",
    impl_name="npu_lightning_indexer_v2",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuLightningIndexerV2(OpImpl):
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
        candidate_topk_blocks: int | None = None, candidate_block_size: int = 8, **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from cann_ops_transformer import lightning_indexer_v2

        if candidate_topk_blocks is None:
            indices, _ = lightning_indexer_v2.lightning_indexer(
                query, key, weights, topk, return_value=0, **kwargs,
            )
            return indices, None
        indices, _, pool, _ = lightning_indexer_v2.lightning_indexer(
            query, key, weights, topk, candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size, **kwargs,
        )
        return indices, pool.contiguous()
