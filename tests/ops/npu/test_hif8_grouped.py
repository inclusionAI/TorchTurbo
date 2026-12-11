"""HiFloat8 stateless grouped GEMM layout and gradient precision checks."""

import copy
import itertools

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("torchao_npu")
from torchao.quantization import quantize_
from torchao_npu.features.training.hifloat8 import HiFloat8Config, HiFloat8GMMConfig
from torchturbo.models.modules.moe.grouped_gemm import GroupedGemm
from torchturbo.ops.providers.npu.grouped_matmul import TorchNpuGroupedMatmul


@pytest.mark.parametrize("dgrad,wgrad", list(itertools.product([False, True], repeat=2)))
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_hif8_grouped_precision_and_layout(dgrad, wgrad, trans_b, empty):
    torch.manual_seed(42)
    counts = torch.tensor([0, 0, 0] if empty else [17, 0, 31], device="npu")
    tokens = 0 if empty else 48
    x = torch.randn(tokens, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    shape = (3, 128, 64) if trans_b else (3, 64, 128)
    weight = torch.randn(shape, device="npu", dtype=torch.bfloat16, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    leaf = GroupedGemm()
    policy = HiFloat8GMMConfig(
        input_dst_type_max=15, weight_dst_type_max=15, grad_dst_type_max=224,
        dgrad=dgrad, wgrad=wgrad,
    )
    quantize_(leaf, HiFloat8Config(grouped_config=policy), filter_fn=lambda module, fqn: True)
    assert not list(leaf.parameters()) and not list(leaf.buffers())
    actual = leaf(x, weight, counts.cumsum(0), trans_b=trans_b)
    if empty:
        matrix = ref_weight[0].t() if trans_b else ref_weight[0]
        expected = ref_x @ matrix
    else:
        expected = TorchNpuGroupedMatmul()(ref_x, ref_weight, counts, trans_b=trans_b)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    for value, reference in [(actual, expected), (x.grad, ref_x.grad), (weight.grad, ref_weight.grad)]:
        error = (value.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-12)
        assert error.item() < 0.09
    if not dgrad:
        torch.testing.assert_close(x.grad, ref_x.grad, atol=0, rtol=0)
    if not wgrad:
        torch.testing.assert_close(weight.grad, ref_weight.grad, atol=0, rtol=0)
    assert torch.count_nonzero(weight.grad[1]).item() == 0


def test_hif8_dense_conversion_owns_forward():
    from torchao_npu.features.training.hifloat8 import HiFloat8LinearConfig
    model = torch.nn.Linear(64, 128, bias=False).to("npu", torch.bfloat16)

    def stale_forward(x):
        raise AssertionError("Unconverted forward was retained")

    model.forward = stale_forward
    quantize_(model, HiFloat8LinearConfig(
        input_dst_type_max=15, weight_dst_type_max=15, grad_dst_type_max=224,
    ))
    x = torch.randn(32, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    y = model(x)
    y.float().square().mean().backward()
    assert torch.isfinite(y).all().item()
    assert torch.isfinite(x.grad).all().item()
