import sys
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F

from torchturbo.ops.providers.cuda.cross_entropy_loss import (
    FlashAttnCrossEntropyLoss,
    FlashAttnTokenCE,
)


@pytest.fixture
def flash_calls(monkeypatch):
    calls = []
    module = ModuleType("flash_attn.ops.triton.cross_entropy")

    def fake_flash(logits, labels, *, ignore_index):
        assert labels.is_contiguous()
        calls.append(ignore_index)
        return F.cross_entropy(logits, labels, reduction="none", ignore_index=ignore_index), None

    module.cross_entropy_loss = fake_flash
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


def test_token_ce_dispatch(flash_calls):
    op = FlashAttnTokenCE()
    assert op.op_spec().priority < FlashAttnCrossEntropyLoss.op_spec().priority
    x = torch.randn(3, 7, requires_grad=True)
    y = torch.tensor([2, 0, -7, 0, 3, 0])[::2]
    out = op(x, y, reduction="none", ignore_index=-7)
    assert out.shape == (3,) and out[1] == 0
    (out * torch.tensor([0.5, 1.0, 0.0])).sum().backward()
    assert x.grad[1:].count_nonzero() == 0
    for reduction in ("mean", "sum"):
        torch.testing.assert_close(
            op(x, y.contiguous(), reduction=reduction, ignore_index=-7),
            F.cross_entropy(x, y, reduction=reduction, ignore_index=-7),
        )
    op(x.double(), y, reduction="none", ignore_index=-7)
    assert flash_calls == [-7, -7]


def test_weighted_chunk_with_ignored_block_and_tail(monkeypatch, flash_calls):
    from torchturbo.models.modules.loss import chunk_loss
    from importlib import import_module
    from torchturbo.ops import OpDispatcher
    from torchturbo.ops.registry import registry
    from torchturbo.runtime.cpu import CpuRuntime

    dispatcher = OpDispatcher(device_runtime=CpuRuntime(), registry=registry)
    monkeypatch.setattr(import_module("torchturbo.ops.ops"), "_OPS", dispatcher)
    monkeypatch.setattr(dispatcher, "cross_entropy_loss", FlashAttnTokenCE())
    hidden = torch.randn(1, 7, 4, requires_grad=True)
    weight = torch.randn(9, 4, requires_grad=True)
    labels = torch.tensor([[-7, -7, -7, 2, 5, 0, 8]])
    scale = torch.tensor([[1., 1., 1., 0.5, 0., 1., 0.25]])
    actual, _ = chunk_loss(
        [hidden], [labels], lm_head=weight, normalizers=[4.0],
        loss_scaling_factors=[1.0], detach_weights=[False],
        loss_scale=[scale], chunk_size=3, ignore_index=-7,
    )
    assert flash_calls == [-7] * 3
    losses = F.cross_entropy(
        F.linear(hidden[0], weight), labels[0], reduction="none", ignore_index=-7
    )
    expected = (losses * scale[0]).sum() / 4
    torch.testing.assert_close(actual, expected)
    inputs = (hidden, weight)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("all_ignored", [False, True])
def test_real_flash_weighted_gradient(all_ignored):
    pytest.importorskip("flash_attn.ops.triton.cross_entropy")
    torch.manual_seed(71)
    x = torch.randn(17, 4097, device="cuda", requires_grad=True)
    y = torch.randint(4097, (17,), device="cuda")
    y[::1 if all_ignored else 3] = -100
    scale = torch.linspace(0, 1, 17, device="cuda")
    actual = FlashAttnTokenCE()(x, y, reduction="none")
    expected = F.cross_entropy(x, y, reduction="none")
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, scale)[0],
        torch.autograd.grad(expected, x, scale)[0],
        rtol=1e-4, atol=1e-6,
    )
