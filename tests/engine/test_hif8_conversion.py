"""Stateless expert conversion and default high precision GEMM contracts."""

import importlib

import pytest
import torch

from torchturbo.models.modules.moe.grouped_gemm import GroupedGemm
from torchturbo.ops import OpPolicy, get_or_create_ops
from torchturbo.runtime.cpu import CpuRuntime


@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_default_grouped_leaf(trans_b, empty, monkeypatch):
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=CpuRuntime(), default_policy=OpPolicy.NATIVE)
    leaf = GroupedGemm()
    x = torch.randn(0 if empty else 3, 4, requires_grad=True)
    w = torch.randn((2, 6, 4) if trans_b else (2, 4, 6), requires_grad=True)
    offsets = torch.tensor([0, 0] if empty else [2, 3])
    y = leaf(x, w, offsets, trans_b)
    matrix = w.transpose(1, 2) if trans_b else w
    expected = torch.cat([x[:2] @ matrix[0], x[2:] @ matrix[1]])
    torch.testing.assert_close(y, expected)
    y.sum().backward()
    assert x.grad is not None and w.grad is not None
    assert not leaf.state_dict()


def test_hif8_mixed_quantize_keeps_parameters_and_reconverts(monkeypatch):
    pytest.importorskip("torchao_npu")
    import torchao.quantization as ao
    from torchao_npu.features.training.hifloat8 import HiFloat8Linear, HiFloat8GMM
    from torchturbo.engine.config import QuantizationConfig
    from torchturbo.models.modules.moe.experts import GroupedMLP
    from torchturbo.models.modules.moe.moe_config import MoEConfig
    from torchturbo.quantization.modules import apply_quantization

    expert = GroupedMLP(2, False, MoEConfig(
        hidden_size=64, moe_ffn_hidden_size=128, params_dtype=torch.bfloat16,
    ))
    model = torch.nn.ModuleDict({
        "dense": torch.nn.Linear(64, 128),
        "experts": expert,
        "lm_head": torch.nn.Linear(64, 128),
    })
    keys = tuple(model.state_dict())
    parameters = {name: id(p) for name, p in model.named_parameters()}
    calls = []
    original = ao.quantize_

    def record(module, config, **kwargs):
        calls.append(type(config).__name__)
        return original(module, config, **kwargs)

    monkeypatch.setattr(ao, "quantize_", record)
    assert apply_quantization(model, QuantizationConfig(enabled=True, format="hif8")) == 2
    assert calls == ["HiFloat8Config"]
    assert type(model["dense"]) is HiFloat8Linear
    assert type(expert.fc1_linear.grouped_gemm) is HiFloat8GMM
    assert type(model["lm_head"]) is torch.nn.Linear
    assert not list(expert.fc1_linear.grouped_gemm.parameters())
    assert not list(expert.fc1_linear.grouped_gemm.buffers())
    assert keys == tuple(model.state_dict())
    assert parameters == {name: id(p) for name, p in model.named_parameters()}
    leaf_id = id(expert.fc1_linear.grouped_gemm)
    assert apply_quantization(model, QuantizationConfig(
        enabled=True, format="hif8", dgrad=False, wgrad=False,
    )) == 2
    assert id(expert.fc1_linear.grouped_gemm) == leaf_id
    assert model["dense"].config.dgrad is False
    assert expert.fc1_linear.grouped_gemm.config.wgrad is False
    model.load_state_dict(model.state_dict(), strict=True)
