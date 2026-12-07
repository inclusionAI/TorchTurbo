"""Check default semantics and SP rebinding for the Qwen4 plugin call sites."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest
import torch

from torchturbo.ops import get_or_create_ops
from torchturbo.runtime.cpu import CpuRuntime


@pytest.mark.parametrize("group_size", [None, 4])
def test_default_qwen4_norm_preserves_output_and_gradients(monkeypatch, group_size):
    from torchturbo.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

    state = importlib.import_module("torchturbo.ops.ops")
    monkeypatch.setattr(state, "_OPS", None)
    dispatcher = get_or_create_ops(device_runtime=CpuRuntime())
    module = Qwen4ExpTextRMSNorm(16, group_size=group_size)
    x = torch.randn(2, 3, 16, requires_grad=True)
    expected = module(x)
    actual = dispatcher.qwen4_rms_norm(module, x)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual.sum(), (x, module.weight))
    expected_grads = torch.autograd.grad(expected.sum(), (x, module.weight))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_parallel_setup_keeps_qsa_dispatch_and_sp_arguments(monkeypatch):
    model = importlib.import_module("torchturbo.models.qwen4_exp.model")
    selected = Mock(return_value=sentinel.attention_output)
    monkeypatch.setattr(model, "ops", SimpleNamespace(qsa_forward=selected))
    monkeypatch.setattr(model, "install_ple_prefetch", Mock())
    monkeypatch.setattr(model, "build_gdn_sp_forward", Mock())
    attention = SimpleNamespace()
    layer = SimpleNamespace(layer_type="full_attention", self_attn=attention, ple=None)
    instance = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=[layer])),
        _ple_prefetch_hook=Mock(),
    )
    group = object()
    model.TurboQwen4ExpForConditionalGeneration.on_parallelized(
        instance, {"sp": {"sp_group": group, "sp_size": 4, "sp_rank": 2}},
    )
    assert attention.forward("hidden", "positions", attention_mask=None) is sentinel.attention_output
    selected.assert_called_once_with(
        attention, "hidden", "positions", attention_mask=None,
        sp_group=group, sp_size=4, sp_rank=2,
    )
