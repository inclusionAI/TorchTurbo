"""Compare packed CANN compression and the empty-block fallback with the native model."""

import pytest
import torch

from torchturbo.models.deepseek_v41.attention import compress_csa2
from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import (
    DeepseekV41TextConfig,
)
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Compressor
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import TurboDevice, get_device_runtime


@pytest.mark.parametrize("bounds", [[0, 9, 16, 17], [0, 1, 2]])
def test_packed_compressor_matches_native(bounds):
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("CANN compressor requires the NPU runtime.")
    dispatcher = get_or_create_ops(device_runtime=runtime)
    if dispatcher.get_impl("csa2_compressor").op_spec().impl_name != "cann_compressor":
        pytest.skip("CANN compressor is unavailable.")

    torch.manual_seed(1806)
    config = DeepseekV41TextConfig(hidden_size=1024, head_dim=512, rms_norm_eps=1e-6)
    model = DeepseekV41Compressor(config, 2)
    model.init_weights(0.02)
    model.bfloat16()
    x = torch.randn(1, bounds[-1] + 3, 1024).bfloat16().requires_grad_()
    cu = torch.tensor(bounds, dtype=torch.int32)
    expected = model(x, PackedAttentionMetadata.from_boundaries(cu, x.size(1)))
    dy = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, (x, *model.parameters()), dy)

    device = runtime.device
    inputs = x.detach().to(device).requires_grad_()
    metadata = PackedAttentionMetadata.from_boundaries(cu.to(device), x.size(1))
    actual = compress_csa2(model.to(device), inputs, metadata)
    grads = torch.autograd.grad(actual, (inputs, *model.parameters()), dy.to(device))
    for fused, native in zip((actual, *grads), (expected, *expected_grads), strict=True):
        assert fused.shape == native.shape
        assert fused.dtype == native.dtype == torch.bfloat16
        error = (fused.detach().cpu().float() - native.detach().float()).norm()
        assert error <= 0.01 * native.detach().float().norm()
