"""Ascend matmul-add accumulates low-precision inputs into FP32 gradients."""

import pytest
import torch

from torchturbo.ops import OpDispatcher, registry
from torchturbo.ops.providers.npu.matmul_add import TorchNpuMatmulAdd
from torchturbo.runtime import is_npu_available
from torchturbo.runtime.npu import NpuRuntime

pytestmark = pytest.mark.skipif(not is_npu_available(), reason="NPU is unavailable")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("impl", [None, "torch_npu_grouped_addmm"], ids=["auto", "native-addmm"])
def test_grouped_wgrad_adds_to_existing_accumulator(dtype, impl):
    dispatcher = OpDispatcher(device_runtime=NpuRuntime(), registry=registry)
    counts = torch.tensor([2, 0, 0, 5, 0], device="npu")
    x = torch.ones((7, 64), dtype=dtype, device="npu")
    dy = torch.full((7, 48), 2, dtype=dtype, device="npu")
    accumulator = torch.full((5, 64, 48), 0.25, dtype=torch.float32, device="npu")
    expected = accumulator.cpu() + 2 * counts.cpu().view(-1, 1, 1)
    dispatcher.grouped_matmul_add(accumulator, x, dy, counts, impl=impl)
    torch.testing.assert_close(accumulator.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_wgrad_preserves_fp32_accumulation(dtype):
    # 1 + 2**-12 is representable in FP32 and rounds to 1 in both input dtypes.
    x = torch.ones((16, 32), dtype=dtype, device="npu")
    dy = torch.zeros((16, 48), dtype=dtype, device="npu")
    dy[0].fill_(1.)
    dy[1].fill_(2**-12)
    accumulator = torch.zeros((32, 48), dtype=torch.float32, device="npu")
    TorchNpuMatmulAdd()(accumulator, x, dy, transpose_lhs=True)
    torch.testing.assert_close(accumulator, torch.full_like(accumulator, 1. + 2**-12), atol=0, rtol=0)
