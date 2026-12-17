"""Compare the training projections with BF16 on the same device."""

import copy
import importlib
from dataclasses import fields
from importlib.util import find_spec

import pytest
import torch
from torch import nn

from torchturbo.engine.config import QuantizationConfig
from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.ops import get_or_create_ops
from torchturbo.quantization.modules import apply_quantization
from torchturbo.runtime.npu import NpuRuntime

pytest.importorskip("torch_npu")
pytest.importorskip("torchao_ascend" if find_spec("torchao_ascend") else "torchao_npu")


@pytest.mark.parametrize("format", ["e4m3", "hif8"])
@pytest.mark.parametrize("dgrad,wgrad", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("counts", [[17, 0, 31], [0, 0, 0]])
def test_fp8_projections(monkeypatch, format, dgrad, wgrad, counts):
    from torchao import hifloat8, mxfp8

    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=NpuRuntime())
    torch.manual_seed(42)
    reference = nn.ModuleDict({
        "dense": nn.Linear(64, 128, bias=False),
        "experts": GroupedMLP(3, False, MoEConfig(
            hidden_size=64, moe_ffn_hidden_size=128, gated_linear_unit=False,
        )),
    }).to("npu", torch.bfloat16)
    with torch.no_grad():
        for p in reference.parameters():
            p.normal_(std=0.02)
    model = copy.deepcopy(reference)
    config = QuantizationConfig(enabled=True, format=format, dgrad=dgrad, wgrad=wgrad)
    recipe = hifloat8.HiFloat8LinearConfig if format == "hif8" else mxfp8.MXFP8LinearConfig
    if not (dgrad and wgrad) and "dgrad" not in {f.name for f in fields(recipe)}:
        with pytest.raises(ValueError, match="dgrad/wgrad"):
            apply_quantization(model, config)
        return

    assert apply_quantization(model, config) == 2
    splits = torch.tensor(counts, device="npu")
    for layer, baseline, args in (
        (model["dense"], reference["dense"], ()),
        (model["experts"].fc1_linear, reference["experts"].fc1_linear, (splits,)),
        (model["experts"].fc2_linear, reference["experts"].fc2_linear, (splits,)),
    ):
        x = torch.randn(sum(counts), layer.in_features, device="npu", dtype=torch.bfloat16)
        actual_x = x.clone().requires_grad_()
        expected_x = x.requires_grad_()
        actual = layer(actual_x, *args)
        expected = baseline(expected_x, *args)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        for result, target, low_precision in (
            (actual, expected, True),
            (actual_x.grad, expected_x.grad, dgrad),
            (layer.weight.grad, baseline.weight.grad, wgrad),
        ):
            assert result.dtype == target.dtype
            if low_precision:
                error = (result.float() - target.float()).norm() / target.float().norm().clamp_min(1e-12)
                assert error.item() < 0.09
            else:
                torch.testing.assert_close(result, target, rtol=0, atol=0)
        if args:
            assert layer.weight.grad.view(3, layer.in_features, -1)[1].count_nonzero().item() == 0
