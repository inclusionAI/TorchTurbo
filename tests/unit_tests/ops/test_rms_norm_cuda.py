"""Unit tests for opt-in CUDA TorchFusedRMSNorm op provider."""

import pytest
import torch

from torchturbo.ops.providers.cuda.rms_norm import TorchFusedRMSNorm
from torchturbo.ops.providers.native.rms_norm import TorchRMSNorm


def test_torch_fused_rms_norm_metadata():
    op = TorchFusedRMSNorm()
    assert op.available() == (hasattr(torch.nn.functional, "rms_norm") and torch.cuda.is_available())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_torch_fused_rms_norm_bf16_parity():
    torch.manual_seed(0)
    device = torch.device("cuda")
    x0 = torch.randn(1024, 1536, device=device, dtype=torch.bfloat16)
    w0 = torch.randn(1536, device=device, dtype=torch.bfloat16)
    dy = torch.randn_like(x0)

    x_ref, w_ref = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    x_new, w_new = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)

    y_ref = TorchRMSNorm()(x_ref, w_ref, 1e-6)
    y_new = TorchFusedRMSNorm()(x_new, w_new, 1e-6)

    y_rel = (y_ref - y_new).float().norm() / (y_ref.float().norm() + 1e-8)
    assert y_rel.item() < 1e-2

    y_ref.backward(dy)
    y_new.backward(dy)
    gx_rel = (x_ref.grad - x_new.grad).float().norm() / (x_ref.grad.float().norm() + 1e-8)
    gw_rel = (w_ref.grad - w_new.grad).float().norm() / (w_ref.grad.float().norm() + 1e-8)
    assert gx_rel.item() < 1e-2
    assert gw_rel.item() < 1e-2
