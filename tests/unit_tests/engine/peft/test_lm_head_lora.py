from copy import deepcopy

import pytest
import torch

from torchturbo.engine.peft import apply_lora_delta, apply_peft, build_lora_delta_map
from torchturbo.models.base import TurboModel
from torchturbo.models.modules import LMHead

pytest.importorskip("peft")


class _HeadModel(TurboModel, torch.nn.Module):
    supports_mtp_detach_heads = True


@pytest.fixture
def head():
    model = _HeadModel()
    model.lm_head = torch.nn.Linear(4, 3)
    config = dict(
        r=2, lora_alpha=3, lora_dropout=0.5, target_modules=["lm_head"],
        lora_bias=True, init_lora_weights=False,
    )
    wrapped = apply_peft(model, config)
    LMHead.prepare(wrapped)
    return model.lm_head


@pytest.mark.parametrize("prepare", [False, True])
def test_head_export_uses_native_linear_layout(prepare):
    from peft.tuners.lora.layer import Linear

    model = _HeadModel()
    model.lm_head = torch.nn.Linear(3, 7, bias=False)
    wrapped = apply_peft(model, dict(
        r=2, target_modules=["lm_head"], fan_in_fan_out=True, init_lora_weights=False,
    ))
    if prepare:
        LMHead.prepare(wrapped)
        assert model._mtp_detach_heads
        assert "_mtp_detach_heads" not in vars(wrapped)
        assert "_mtp_detach_heads" not in vars(model.lm_head)
    else:
        assert type(model.lm_head) is Linear
    inputs = torch.randn(4, 3)
    weight = apply_lora_delta(model.lm_head.weight, "lm_head.weight", build_lora_delta_map(wrapped))
    torch.testing.assert_close(torch.nn.functional.linear(inputs, weight), model.lm_head(inputs))


@pytest.mark.parametrize("mode", ["active", "merged", "disabled_after_merge"])
def test_detached_head_matches_peft_with_bias_and_dropout(head, mode):
    if mode != "active":
        head.merge()
    if mode == "disabled_after_merge":
        head.enable_adapters(False)
    head.base_layer.requires_grad_(True)
    reference = deepcopy(head)
    x = torch.randn(5, 4, requires_grad=True)
    rng = torch.get_rng_state()
    expected = reference(x=x)
    (expected_grad,) = torch.autograd.grad(expected.sum(), x)

    torch.set_rng_state(rng)
    actual = head(x=x, detach_weight=True)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(x.grad, expected_grad)
    assert all(param.grad is None for param in head.parameters())
    assert head.merged == reference.merged
    if mode == "disabled_after_merge":
        torch.testing.assert_close(head.base_layer.weight, reference.base_layer.weight)
        torch.testing.assert_close(head.base_layer.bias, reference.base_layer.bias)


def test_detached_head_routes_mixed_batch(head):
    head.eval()
    head.base_layer.requires_grad_(True)
    x = torch.randn(2, 4)
    expected = torch.cat([head(x[:1]), head.base_layer(x[1:])])
    actual = head(x, adapter_names=["default", "__base__"], detach_weight=True)

    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad
