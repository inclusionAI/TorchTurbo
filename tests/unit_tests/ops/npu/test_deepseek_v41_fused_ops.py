"""Run C05 forward/backward comparisons on an Ascend device."""

import pytest
import torch
import torch.nn.functional as F

from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41RMSNorm,
)
from torchturbo.models.deepseek_v41.npu import (
    _fused_grouped_activation,
    _fused_rms_norm,
)
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import TurboDevice, get_device_runtime


@pytest.fixture(autouse=True)
def npu():
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("This test requires the NPU runtime.")
    get_or_create_ops(device_runtime=runtime)
    torch.manual_seed(1806)
    return runtime.device


def _compare(native, fused, inputs, *, outputs_tol, grads_tol):
    def run(operation):
        values = [x.detach().clone().requires_grad_() for x in inputs]
        outputs = operation(*values)
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        loss = sum(
            (output.float().flatten() * torch.linspace(-0.7, 0.9, output.numel(), device=output.device)).sum()
            for output in outputs
        )
        grads = torch.autograd.grad(loss, values)
        return tuple(output.detach().cpu() for output in outputs), tuple(grad.cpu() for grad in grads)

    ref_outputs, ref_grads = run(native)
    outputs, grads = run(fused)
    for actual, expected in zip(outputs, ref_outputs, strict=True):
        torch.testing.assert_close(actual, expected, **outputs_tol)
    for actual, expected in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(actual, expected, **grads_tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_preserves_fp32_gamma(npu, dtype):
    native = DeepseekV41RMSNorm(128, 1e-6).to(npu)
    with torch.no_grad():
        native.weight.copy_(torch.linspace(0.8, 1.2, 128, device=npu))
    x = torch.randn(2, 5, 128, device=npu, dtype=dtype)
    weight = native.weight.detach()

    def reference(x, gamma):
        norm = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + native.variance_epsilon)
        return (norm * gamma).to(x.dtype)

    def fused(x, gamma):
        from types import SimpleNamespace

        return _fused_rms_norm(SimpleNamespace(weight=gamma, variance_epsilon=native.variance_epsilon), x)

    _compare(reference, fused, [x, weight], outputs_tol={"rtol": 1e-2, "atol": 3e-3},
             grads_tol={"rtol": 2e-2, "atol": 7e-3})


def test_grouped_activation_clamps_before_silu_and_weights_before_cast(npu):
    from types import SimpleNamespace

    dtype = torch.bfloat16
    gate = torch.linspace(-2, 2, 256, device=npu).reshape(2, 128).to(dtype)
    up = torch.linspace(1.5, -1.5, 256, device=npu).reshape(2, 128).to(dtype)
    values = torch.cat((gate, up), dim=-1)
    probs = torch.tensor([[0.37193], [0.79479]], device=npu)
    limit = 0.7

    def reference(x, p):
        a, b = x.float().chunk(2, dim=-1)
        return (F.silu(a.clamp(max=limit)) * b.clamp(-limit, limit) * p).to(x.dtype)

    expert = SimpleNamespace(swiglu_limit=limit)
    _compare(reference, lambda *args: _fused_grouped_activation(expert, *args), [values, probs],
             outputs_tol={"rtol": 0, "atol": 0}, grads_tol={"rtol": 1e-3, "atol": 2e-4})
    a, b = values.float().chunk(2, dim=-1)
    rounded_early = (F.silu(a.clamp(max=limit)) * b.clamp(-limit, limit)).to(dtype)
    assert not torch.equal((rounded_early * probs).to(dtype), reference(values, probs))
