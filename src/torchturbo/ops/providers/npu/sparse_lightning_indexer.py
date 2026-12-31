"""CANN sparse Lightning Indexer over a candidate block pool."""

from __future__ import annotations

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op
from .lightning_indexer_v2 import NpuLightningIndexerV2, _tnd_indexer_options


@register_op(
    op_name="sparse_lightning_indexer",
    impl_name="npu_sparse_lightning_indexer",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuSparseLightningIndexer(OpImpl):
    validate_packed_layout = staticmethod(NpuLightningIndexerV2.validate_packed_layout)

    def available(self) -> bool:
        try:
            import cann_ops_transformer as kernels

            return callable(kernels.sparse_lightning_indexer)
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int,
        candidates: torch.Tensor, *, candidate_block_size: int,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        cmp_residual_k: torch.Tensor | None, cmp_ratio: int,
    ) -> torch.Tensor:
        from cann_ops_transformer import sparse_lightning_indexer

        indices, _ = sparse_lightning_indexer(
            query.bfloat16(), key.bfloat16(), weights, topk, candidates, candidate_block_size=candidate_block_size,
            max_seqlen_q=-1, **_tnd_indexer_options(cu_seqlens_q, cu_seqlens_k, cmp_residual_k, cmp_ratio),
        )
        return indices
