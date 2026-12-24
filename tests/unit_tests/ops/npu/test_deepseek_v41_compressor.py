"""Validate selection of the CANN compressor and its empty-block fallback."""

from unittest.mock import patch

import pytest
import torch

from unit_tests.models.deepseek_v41.reference_csa2 import assert_cann_matches_torch, csa2_case
from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Compressor
from torchturbo.models.deepseek_v41.npu import select_compressor
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import TurboDevice, get_device_runtime


def test_selected_cann_compressor_matches_effective_bf16_reference(record_property):
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("CANN compressor requires the NPU runtime.")
    get_or_create_ops(device_runtime=runtime)
    fused = select_compressor(1024)
    if fused is None:
        pytest.skip("CANN compressor is unavailable.")
    lengths = (9, 7, 1)
    config, x, dy, master = csa2_case(1024, lengths, seed=1806)
    errors = assert_cann_matches_torch(config, x, dy, master, lengths, fused)
    for name, error in errors.items():
        record_property(f"{name}_relative_l2", error)


def test_selected_compressor_uses_native_for_empty_blocks(monkeypatch):
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("CANN compressor requires the NPU runtime.")
    vendor = pytest.importorskip("cann_ops_transformer")
    monkeypatch.delenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", raising=False)
    get_or_create_ops(device_runtime=runtime)
    device = runtime.device
    config = DeepseekV41TextConfig(hidden_size=1024, head_dim=512, rms_norm_eps=1e-6)
    model = DeepseekV41Compressor(config, 2).to(device=device, dtype=torch.bfloat16)
    model.init_weights(0.02)
    x = torch.ones(1, 2, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)
    segment_ids = torch.tensor([[1, 2]], device=device)
    positions = torch.zeros_like(segment_ids)
    with patch.object(vendor, "compressor") as kernel:
        fused = select_compressor(1024)
        assert fused is not None
        output = fused(model, x, segment_ids, positions)
        assert output.shape == (1, 0, 512)
        assert output.dtype is torch.bfloat16
        output.sum().backward()
        kernel.assert_not_called()
    for leaf in (x, model.wkv.weight, model.wgate.weight, model.norm.weight):
        assert leaf.grad is not None
        assert leaf.grad.count_nonzero().item() == 0
