"""Ordinary Torch oracle for CSA2 with the BF16 operands exposed by FSDP2."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Compressor

RELATIVE_L2_LIMIT = 0.01


def torch_csa2(x, wkv, wgate, norm, lengths, eps):
    # Cast each projection's inputs once so gradients round at the same leaf boundaries.
    kv = F.linear(x[0].float(), wkv.float())
    scores = F.linear(x[0].float(), wgate.float())
    parts = []
    start = 0
    for length in lengths:
        stop = start + length // 2 * 2
        values = kv[start:stop].reshape(-1, 2, norm.numel())
        gates = scores[start:stop].reshape_as(values)
        parts.append((values * gates.softmax(dim=1)).sum(dim=1))
        start += length
    pooled = torch.cat(parts).to(x.dtype)
    values = pooled.float()
    inverse_rms = (values.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (values * inverse_rms * norm.float()).to(x.dtype).unsqueeze(0), pooled


def csa2_case(hidden_size, lengths, *, seed, after_adamw=False):
    generator = torch.Generator().manual_seed(seed)
    config = SimpleNamespace(
        hidden_size=hidden_size, head_dim=512, qk_rope_head_dim=64, rms_norm_eps=1e-6,
    )
    x = torch.randn(1, sum(lengths) + 3, hidden_size, generator=generator).bfloat16()
    dy = torch.randn(1, sum(n // 2 for n in lengths), config.head_dim, generator=generator).bfloat16()
    shape = (config.head_dim, hidden_size)
    initial = (
        torch.randn(shape, generator=generator) * 0.02,
        torch.randn(shape, generator=generator) * 0.02,
        torch.ones(config.head_dim),
    )
    master = tuple(nn.Parameter(weight.bfloat16().float()) for weight in initial)
    if after_adamw:
        optimizer = torch.optim.AdamW(master, lr=1e-4, weight_decay=0.0, foreach=False)
        reference, _ = torch_csa2(x, *(weight.bfloat16() for weight in master), lengths, config.rms_norm_eps)
        reference.backward(dy)
        optimizer.step()
        assert all(weight.dtype is torch.float32 for weight in master)
        assert any(torch.any(weight != weight.bfloat16().float()) for weight in master[:2])
    return config, x, dy, tuple(weight.detach() for weight in master)


def assert_cann_matches_torch(config, x, dy, master, lengths, run_fused):
    import torch_npu

    device = torch.device("npu")
    # Both graphs differentiate BF16 leaves, as in the FSDP runtime forward.
    effective = tuple(weight.bfloat16() for weight in master)
    reference_inputs = (
        x.clone().requires_grad_(),
        *(weight.clone().requires_grad_() for weight in effective),
    )
    expected, expected_latent = torch_csa2(*reference_inputs, lengths, config.rms_norm_eps)
    expected_grads = torch.autograd.grad(expected, reference_inputs, dy)

    model = DeepseekV41Compressor(config, 2)
    model.wkv.weight, model.wgate.weight, model.norm.weight = (
        nn.Parameter(weight.to(device)) for weight in effective
    )
    device_x = x.to(device).requires_grad_()
    actual_inputs = (device_x, model.wkv.weight, model.wgate.weight, model.norm.weight)
    assert all(value.is_leaf and value.dtype is torch.bfloat16 for value in actual_inputs)
    segment_ids = torch.tensor(
        [[segment for segment, length in enumerate(lengths, 1) for _ in range(length)] + [0] * 3],
        device=device,
    )
    positions = torch.tensor(
        [[position for length in lengths for position in range(length)] + [0] * 3], device=device,
    )
    real_norm = torch_npu.npu_rms_norm
    latents = []

    def trace_norm(latent, weight, eps):
        assert latent.dtype is torch.bfloat16
        assert weight.dtype is torch.float32
        torch.testing.assert_close(weight, model.norm.weight.float(), rtol=0, atol=0)
        latents.append(latent.detach().cpu())
        return real_norm(latent, weight, eps)

    with patch.object(torch_npu, "npu_rms_norm", trace_norm):
        actual = run_fused(model, device_x, segment_ids, positions)
        assert actual.shape == expected.shape and actual.dtype is torch.bfloat16
        actual_grads = torch.autograd.grad(actual, actual_inputs, dy.to(device))
    assert len(latents) == 1
    metrics = {
        "pooled_latent": (latents[0], expected_latent),
        "output": (actual, expected),
    }
    for name, actual_grad, expected_grad in zip(
        ("input", "wkv", "wgate", "norm"), actual_grads, expected_grads, strict=True,
    ):
        metrics[name] = (actual_grad, expected_grad)
    errors = {}
    for name, (value, target) in metrics.items():
        assert value.dtype is target.dtype is torch.bfloat16, name
        value, target = value.detach().float().cpu(), target.detach().float().cpu()
        assert torch.isfinite(value).all(), name
        relative_l2 = ((value - target).norm() / target.norm().clamp_min(1e-12)).item()
        assert relative_l2 <= RELATIVE_L2_LIMIT, f"{name}: relative L2 error {relative_l2}"
        errors[name] = relative_l2
    input_gradient = actual_grads[0][0]
    start = 0
    for length in lengths:
        if length % 2:
            assert input_gradient[start + length - 1].count_nonzero().item() == 0
        start += length
    assert input_gradient[start:].count_nonzero().item() == 0
    return errors
