"""Grouped projections with strided, frozen, and empty expert weight banks."""

import sys
from types import SimpleNamespace

import pytest
import torch

from torchturbo.ops.providers.cuda.grouped_matmul import GroupedGemmMatmul
from torchturbo.ops.providers.native.grouped_matmul import TorchGroupedMatmul


@pytest.mark.parametrize("trans_b", [False, True])
def test_native_grouped_matmul_accepts_strided_weights(trans_b):
    weights = torch.arange(8.).reshape(2, 2, 2).transpose(1, 2).requires_grad_()
    x = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
    actual = TorchGroupedMatmul()(x, weights, torch.tensor([1, 1]), trans_b=trans_b)
    expected = [[4., 7.], [36., 43.]] if trans_b else [[2., 8.], [32., 46.]]
    torch.testing.assert_close(actual, torch.tensor(expected))
    actual.sum().backward()
    expected_dw = x.detach().view(2, 2, 1).expand(2, 2, 2)
    torch.testing.assert_close(weights.grad, expected_dw.transpose(1, 2) if trans_b else expected_dw)


@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("counts,train_active", [
    pytest.param([1, 0, 0, 0], False, id="only-empty-banks-trainable"),
    pytest.param([1, 0, 0, 2], True, id="mixed"),
    pytest.param([0, 0, 0, 0], True, id="all-empty"),
])
@pytest.mark.parametrize("provider", [TorchGroupedMatmul, GroupedGemmMatmul], ids=["native", "grouped-gemm"])
def test_grouped_matmul_empty_banks_preserve_autograd(monkeypatch, provider, counts, train_active, trans_b):
    def reference(x, weight, counts, *, trans_b):
        rows = torch.repeat_interleave(torch.arange(len(counts)), counts)
        matrices = weight.transpose(-1, -2) if trans_b else weight
        return torch.bmm(x.unsqueeze(1), matrices.index_select(0, rows)).squeeze(1)

    if provider is GroupedGemmMatmul:
        monkeypatch.setitem(sys.modules, "grouped_gemm", SimpleNamespace(ops=SimpleNamespace(gmm=reference)))
    counts = torch.tensor(counts)
    sizes = [1, 2, 0, 1]
    x = torch.arange(int(counts.sum()) * 2, dtype=torch.float32).reshape(-1, 2).requires_grad_(train_active)
    weights = torch.arange(sum(sizes) * 6, dtype=torch.float32).view(-1, 2, 3)
    # Inactive rows must contribute zeros even if their stored weights are nonfinite.
    weights[counts == 0] = float("nan")
    if trans_b:
        weights = weights.transpose(1, 2)
    banks = tuple(
        bank.detach().requires_grad_(train_active or i in (1, 2))
        for i, bank in enumerate(weights.split(sizes))
    )
    actual = provider()(x, banks, counts, trans_b=trans_b)
    ref_x = x.detach().requires_grad_()
    ref_weight = weights.detach().requires_grad_()
    expected = reference(ref_x, ref_weight, counts, trans_b=trans_b)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    if train_active:
        torch.testing.assert_close(x.grad, ref_x.grad)
    for bank, ref_grad in zip(banks, ref_weight.grad.split(sizes)):
        if bank.requires_grad:
            torch.testing.assert_close(bank.grad, ref_grad)
        else:
            assert bank.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("trans_b", [False, True])
def test_torch_grouped_mm_cuda_parity_and_empty_experts(trans_b):
    from torchturbo.ops.providers.cuda.torch_grouped_mm import TorchGroupedMM

    op_new = TorchGroupedMM()
    if not op_new.available():
        pytest.skip("torch.nn.functional.grouped_mm unavailable")

    torch.manual_seed(7)
    device = torch.device("cuda")
    E, H, I = 16, 64, 128
    counts = torch.tensor([0, 5, 0, 11, 3, 0, 8, 2, 0, 7, 1, 0, 4, 6, 0, 9], device=device, dtype=torch.int32)
    M = int(counts.sum().item())
    x0 = torch.randn(M, H, device=device, dtype=torch.bfloat16)
    w_shape = (E, I, H) if trans_b else (E, H, I)
    w0 = torch.randn(w_shape, device=device, dtype=torch.bfloat16) * 0.05
    w0[counts == 0] = float("nan")

    x_ref, w_ref = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    x_new, w_new = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)

    y_ref = TorchGroupedMatmul()(x_ref, w_ref, counts, trans_b=trans_b)
    y_new = op_new(x_new, w_new, counts, trans_b=trans_b)
    assert not torch.isnan(y_new).any()
    torch.testing.assert_close(y_new, y_ref, rtol=1e-2, atol=1e-2)

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_new.backward(dy)
    torch.testing.assert_close(x_new.grad, x_ref.grad, rtol=1e-2, atol=1e-2)
    active = counts > 0
    torch.testing.assert_close(w_new.grad[active], w_ref.grad[active], rtol=1e-2, atol=1e-2)
    assert not torch.isnan(w_new.grad[~active]).any()
    assert w_new.grad[~active].abs().max().item() == 0.0

    # Verify broadcast-stride .sum().backward() also succeeds cleanly
    x_sum = x0.clone().requires_grad_(True)
    w_sum = torch.nan_to_num(w0, nan=0.0).requires_grad_(True)
    op_new(x_sum, w_sum, counts, trans_b=trans_b).sum().backward()
    assert x_sum.grad is not None and w_sum.grad is not None
