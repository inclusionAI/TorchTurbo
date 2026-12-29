"""HybridEP transport with Ascend token permutation kernels."""

from __future__ import annotations

import torch
from typing_extensions import override

from torchturbo.runtime import TurboDevice

from ...base import OpImplKind
from ...registry import register_op
from ..native.hybrid_ep import TorchHybridEPCombine, TorchHybridEPDispatch
from .moe_permutation import NpuMoEMaskPermutation, NpuMoEMaskUnpermutation, NpuMoESortChunks


def _permutation_kernels_available() -> bool:
    try:
        from torch_npu import npu_moe_token_permute, npu_moe_token_unpermute  # noqa: F401
    except ImportError:
        return False
    return True


@register_op(
    op_name="hybrid_ep_dispatch",
    impl_name="npu_hybrid_ep_dispatch",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuHybridEPDispatch(TorchHybridEPDispatch):
    _permute = NpuMoEMaskPermutation()
    _sort_chunks = NpuMoESortChunks()
    _chunk_metadata_on_device = True

    @override
    def available(self) -> bool:
        return _permutation_kernels_available()

    @override
    def _route_histogram(self, ids: torch.Tensor, num_experts: int) -> torch.Tensor:
        # The vector histogram kernel is ~10x faster than the scatter fallback at dispatch sizes.
        from ._kernels.route_histogram import launch_route_histogram

        return launch_route_histogram(ids, num_experts)


@register_op(
    op_name="hybrid_ep_combine",
    impl_name="npu_hybrid_ep_combine",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuHybridEPCombine(TorchHybridEPCombine):
    _unpermute = NpuMoEMaskUnpermutation()
    _sort_chunks = NpuMoESortChunks()

    @override
    def available(self) -> bool:
        return _permutation_kernels_available()
