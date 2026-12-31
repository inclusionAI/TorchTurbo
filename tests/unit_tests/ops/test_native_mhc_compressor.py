"""Compare dispatched mHC and packed CSA2 with the unpatched reference model."""

import pytest
import torch

from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41Compressor,
    DeepseekV41HyperConnections,
    HcPost,
    collapse_hc,
)
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.ops import OpDispatcher, OpPolicy, registry
from torchturbo.runtime.cpu import CpuRuntime


def _compare(actual, expected, inputs):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    grads = tuple(torch.randn_like(tensor) for tensor in expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grads),
        torch.autograd.grad(expected, inputs, grads),
        atol=0, rtol=0,
    )


@pytest.mark.parametrize("dtype,n", [(torch.bfloat16, 4), (torch.float32, 2)])
def test_delayed_mhc(dtype, n):
    torch.manual_seed(1806)
    ops = OpDispatcher(device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
    hc = DeepseekV41HyperConnections(n, 20, 1e-6, 1e-5)
    x = torch.randn(2, 3, n, 8, dtype=dtype, requires_grad=True)
    phi = torch.randn(n * (n + 2), n * 8, requires_grad=True)
    alpha = torch.randn(3, requires_grad=True)
    bias = torch.randn(phi.size(0), requires_grad=True)
    premix = torch.randn(2, 3, n, requires_grad=True)
    inputs = (x, phi, alpha, bias, premix)
    hidden, post, comb, pre = ops.mhc_pre_sinkhorn_premix(*inputs, 1e-6, 1e-5)
    actual = ops.mhc_post(x, comb.unflatten(-1, (n, n)), hidden, post)
    ref_pre, ref_post, ref_comb = hc.mixes(x, phi, alpha, bias)
    ref_hidden = collapse_hc(x, premix)
    expected = HcPost()(ref_hidden, x, ref_post, ref_comb)
    reference = (expected, ref_pre, ref_hidden, ref_post, ref_comb.flatten(-2))
    _compare((actual, pre, hidden, post, comb), reference, inputs)


@pytest.mark.parametrize("bounds", [[0, 3, 4, 8, 13], [0, 1, 2]])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_csa2(bounds, dtype):
    torch.manual_seed(1806)
    ops = OpDispatcher(device_runtime=CpuRuntime(), registry=registry)
    compressor = DeepseekV41Compressor(DeepseekV41TextConfig(hidden_size=8, head_dim=4), 2)
    compressor.norm = torch.nn.Identity()
    x = torch.randn(1, bounds[-1], 8, dtype=dtype, requires_grad=True)
    cu = torch.tensor(bounds, dtype=torch.int32)
    metadata = PackedAttentionMetadata.from_boundaries(cu, x.size(1))
    wkv, wgate = compressor.wkv.weight, compressor.wgate.weight
    actual = ops.csa2_compressor(x, wkv, wgate, cu, metadata.block_bounds(2)[-1], compressor.head_dim)
    # A second consumer makes a change to the BF16 accumulation order observable.
    expected = compressor(x, metadata)[0]
    _compare((actual, x * 2), (expected, x * 2), (x, wkv, wgate))
