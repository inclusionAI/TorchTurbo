"""CANN LightningIndexerV2 for packed QSA block selection."""

from __future__ import annotations

import itertools

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImplKind
from ...registry import register_op
from ..native.qsa import TorchQsaIndexer


def _load_liv2():
    try:
        import cann_ops_transformer_qwen38liv2 as ops
    except ImportError:
        import cann_ops_transformer as ops
    return ops.lightning_indexer


@register_op(
    op_name="qsa_indexer",
    impl_name="npu_liv2_qsa_indexer",
    kind=OpImplKind.CUSTOM,
    priority=-10,
    devices=(TurboDevice.NPU,),
)
class NpuLiv2QsaIndexer(TorchQsaIndexer):
    def available(self) -> bool:
        try:
            return callable(_load_liv2())
        except (ImportError, AttributeError, OSError):
            return False

    def __call__(
        self, query: torch.Tensor, keys: torch.Tensor, cu_seq_lens: torch.Tensor,
        *, query_offset: int, block_size: int, topk: int,
        projection_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        # CANN consumes the projection precision even when RoPE promotes Q/K to FP32.
        if projection_dtype is not None:
            query = query.to(projection_dtype)
            keys = keys.to(projection_dtype)
        boundaries = cu_seq_lens.tolist()
        length, heads, width = query.shape
        blocks = query.new_full((1, length, topk), -1, dtype=torch.int32)
        weights = query.new_full((1, length, heads), width ** -0.5, dtype=torch.float32)
        key_offset = 0
        for start, stop in itertools.pairwise(boundaries):
            sample_offset = key_offset
            key_offset += (stop - start) // block_size
            first = max(start, query_offset)
            end = min(stop, query_offset + length)
            visible = (end - start) // block_size
            if first >= end or visible == 0:
                continue
            rows = slice(first - query_offset, end - query_offset)
            sample_keys = keys[sample_offset : sample_offset + visible]
            residual = query.new_tensor([(end - start) % block_size], dtype=torch.int32)
            selected = _load_liv2()(
                query[rows].unsqueeze(0).contiguous(),
                sample_keys[None, :, None].contiguous(), weights[:, rows], topk,
                cmp_residual_k=residual, metadata=None, max_seqlen_q=-1,
                layout_q="BSND", layout_k="BSND", mask_mode=3, cmp_ratio=block_size,
                return_value=0, candidate_topk_blocks=-1, candidate_block_size=8,
            )[0][0, :, 0]
            complete = (torch.arange(first, end, device=query.device) + 1 - start) // block_size
            blocks[0, rows, :selected.shape[-1]] = selected.masked_fill(
                (selected < 0) | (selected >= complete[:, None]), -1
            )
        return self._blocks_to_token_ids(
            blocks, boundaries, query_offset=query_offset, block_size=block_size,
        )
