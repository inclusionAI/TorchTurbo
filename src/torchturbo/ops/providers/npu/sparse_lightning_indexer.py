"""CANN sparse Lightning Indexer over a candidate block pool."""

from __future__ import annotations

from typing import Any

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="sparse_lightning_indexer",
    impl_name="npu_sparse_lightning_indexer",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuSparseLightningIndexer(OpImpl):
    def available(self) -> bool:
        try:
            import cann_ops_transformer as kernels

            return callable(kernels.sparse_lightning_indexer)
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int,
        candidates: torch.Tensor, *, candidate_block_size: int, **kwargs: Any,
    ) -> torch.Tensor:
        from cann_ops_transformer import sparse_lightning_indexer

        indices, _ = sparse_lightning_indexer(
            query, key, weights, topk, candidates, candidate_block_size=candidate_block_size, **kwargs,
        )
        return indices
