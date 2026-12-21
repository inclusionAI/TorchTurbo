"""Grouped linear with packed weights and externally stored FP32 weight gradients."""

import importlib

import pytest
import torch

from torchturbo.models.modules.moe.grouped_linear import grouped_linear
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import is_npu_available
from torchturbo.runtime.cpu import CpuRuntime
from torchturbo.runtime.npu import NpuRuntime


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("npu", marks=pytest.mark.skipif(not is_npu_available(), reason="requires NPU")),
])
@pytest.mark.parametrize(("counts", "wgrad_counts"), [
    pytest.param((3, 0, 2, 1), None, id="all-experts"),
    pytest.param((0, 0, 0, 0), None, id="empty-rank"),
    pytest.param((3, 0, 2, 0), (3, 0, 2), id="owners-and-one-replica"),
    pytest.param((0, 3, 0, 0), (0, 3), id="owners-only"),
])
def test_bf16_grouped_projection_returns_fp32_expert_gradients(monkeypatch, device, counts, wgrad_counts):
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=CpuRuntime() if device == "cpu" else NpuRuntime())
    generator = torch.Generator().manual_seed(40)
    values = torch.randn(sum(counts), 64, generator=generator)
    weights = torch.randn(4, 64, 48, generator=generator).bfloat16()
    dy = torch.randn(sum(counts), 48, generator=generator).bfloat16()
    x = values.to(device).requires_grad_()
    owner, replica = (bank.to(device) for bank in weights.chunk(2))
    weight_gradients = []
    with torch.autocast(device, dtype=torch.bfloat16):
        output = grouped_linear(
            x, torch.tensor(counts), weight=(owner, replica), wgrad_store=weight_gradients.append,
            wgrad_counts=None if wgrad_counts is None else torch.tensor(wgrad_counts),
        )
    output.backward(dy.to(device))

    expected_y, expected_dx, expected_dw = [], [], []
    token_groups = values.detach().bfloat16().float().split(counts)
    for tokens, grad, weight in zip(token_groups, dy.float().split(counts), weights.float(), strict=True):
        expected_y.append(tokens @ weight)
        expected_dx.append(grad @ weight.T)
        expected_dw.append(tokens.T @ grad)
    torch.testing.assert_close(output.cpu(), torch.cat(expected_y).bfloat16())
    torch.testing.assert_close(x.grad.cpu(), torch.cat(expected_dx).bfloat16().float())
    dw, = weight_gradients
    # The store receives all owner gradients, including empty owners, and the requested replica rows.
    rows = len(counts) if wgrad_counts is None else len(wgrad_counts)
    torch.testing.assert_close(dw.cpu(), torch.stack(expected_dw[:rows]))
