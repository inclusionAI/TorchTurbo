"""Packed GLM5 Next KDA layout, dispatch, and training contracts."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import torchturbo.ops as turbo_ops
from torchturbo.models.bailing_hybrid.naive_kda import (
    naive_kda_lowerbound_gate,
    naive_recurrent_kda,
)
from torchturbo.models.glm5_next import Glm5NextTextConfig, npu
from torchturbo.models.glm5_next.modeling_glm5_next import (
    Glm5NextTextLinearAttention,
    l2norm,
)
from torchturbo.ops.packed_params import build_packed_params
from torchturbo.runtime.cpu import CpuRuntime


@pytest.fixture(autouse=True)
def isolated_kda_state(monkeypatch):
    monkeypatch.setattr(sys.modules["torchturbo.ops.ops"], "_OPS", None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        yield


@pytest.fixture
def attention():
    config = Glm5NextTextConfig(
        hidden_size=8, linear_num_heads=2, linear_head_dim=4, kda_backend="torch",
    )
    layer = Glm5NextTextLinearAttention(config, layer_idx=0)
    torch.nn.init.zeros_(layer.A_log)
    torch.nn.init.zeros_(layer.dt_bias)
    return layer


@pytest.mark.parametrize(
    "segments, prefix",
    [
        ([[(0, 3), (3, 8)]], True),
        ([[(0, 3), (3, 6)]], True),
        ([[(0, 8)], [(0, 2), (2, 5)]], True),
        ([[(0, 3), (5, 8)], [(1, 4)]], False),
        ([[(0, 6)], [(0, 8)]], False),
    ],
)
def test_packed_kda_matches_per_segment_forward_and_gradients(attention, segments, prefix):
    hidden = torch.randn(len(segments), 8, 8, requires_grad=True)
    runs = tuple(tuple(row) for row in segments)
    indices, _, _, _ = npu._kda_pack_metadata(runs, 8, hidden.device)
    assert (indices is None) == prefix

    expected = attention(hidden, segments=segments)
    actual = checkpoint(
        npu._kda_forward, attention, hidden, segments, use_reentrant=False
    )
    torch.testing.assert_close(actual, expected)
    inputs = (hidden, *attention.parameters())
    grad = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
    )


def test_empty_kda_keeps_unused_gradients(attention):
    hidden = torch.randn(1, 8, 8, requires_grad=True)
    out = npu._kda_forward(attention, hidden, [[]])
    out.sum().backward()
    torch.testing.assert_close(out, torch.zeros_like(out))
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
    assert attention.q_proj.weight.grad is not None
    assert attention.k_proj.weight.grad is None
    assert attention.v_proj.weight.grad is None


@pytest.mark.parametrize(
    "policy, overrides",
    [
        (turbo_ops.OpPolicy.CUSTOM, {}),
        (turbo_ops.OpPolicy.NATIVE, {}),
        (turbo_ops.OpPolicy.AUTO, {"kda": "ascendc_kda"}),
    ],
)
def test_unsupported_ascendc_inputs_respect_dispatch_policy(monkeypatch, policy, overrides):
    dispatcher = SimpleNamespace(default_policy=policy, overrides=overrides)
    monkeypatch.setattr(npu, "get_ops", lambda: dispatcher)
    assert npu._kda_auto_impl("kda", ascendc_supported=False) is None


@pytest.mark.parametrize(
    "lower_bound, expected_impl", [(-5.0, None), (None, "fla_kda")]
)
def test_kda_dispatch_preserves_local_heads_and_boundaries(
    monkeypatch, lower_bound, expected_impl
):
    config = Glm5NextTextConfig(
        hidden_size=8,
        linear_num_heads=2,
        linear_head_dim=128,
        linear_lower_bound=lower_bound,
        kda_backend="auto",
    )
    layer = Glm5NextTextLinearAttention(config, layer_idx=0).bfloat16()
    layer.sp_size, layer.sp_rank = 2, 1
    torch.nn.init.normal_(layer.A_log)
    torch.nn.init.normal_(layer.dt_bias)
    monkeypatch.setenv("TORCHTURBO_GLM5_KDA_CONV", "varlen")
    monkeypatch.setenv("TORCHTURBO_GLM5_KDA_EXCHANGE", "merged")
    conv = Mock(side_effect=lambda **kw: (kw["x"], None))
    chunk = Mock(side_effect=lambda **kw: (kw["v"].unflatten(-1, (1, 128)), None))
    monkeypatch.setattr(npu, "ops", SimpleNamespace(causal_conv1d=conv, kda=chunk))
    turbo_ops.get_or_create_ops(device_runtime=CpuRuntime())

    def exchange(module, x, inverse=False):
        if inverse:
            return x[:, 4:].repeat(1, 1, 2, 1)
        assert x.shape == (1, 4, 2, 4 * 128 + 1)
        return x[:, :, 1:].repeat(1, 2, 1, 1)

    monkeypatch.setattr(npu, "_exchange", exchange)
    hidden = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    npu._kda_forward(layer, hidden, [[(0, 2), (2, 7)]])

    chunk.assert_called_once()
    args = chunk.call_args.kwargs
    assert args["impl"] == expected_impl
    assert args["use_qk_l2norm_in_kernel"] is True
    assert args["use_gate_in_kernel"] is True
    assert args["use_beta_sigmoid_in_kernel"] is False
    assert args["output_final_state"] is False
    assert args["safe_gate"] == (lower_bound is not None)
    assert args["cu_seqlens"].tolist() == [0, 2, 7]
    torch.testing.assert_close(args["A_log"], layer.A_log[1:])
    torch.testing.assert_close(args["dt_bias"], layer.dt_bias[128:])
    beta = layer.b_proj(hidden).sigmoid()[:, :, 1:]
    torch.testing.assert_close(args["beta"], beta.repeat(1, 2, 1)[:, :7].float())
    assert conv.call_count == 3
    for call, key in zip(conv.call_args_list, ("q", "k", "v")):
        params = call.kwargs["packed_params"]
        assert params.cu_seqlens is args["cu_seqlens"]
        assert params.cu_seqlens_list == [0, 2, 7]
        assert call.kwargs["activation"] is None
        assert call.kwargs["impl"] is None
        expected = torch.nn.functional.silu(call.kwargs["x"])
        assert expected.shape == (1, 7, 128)
        torch.testing.assert_close(args[key], expected)
    torch.testing.assert_close(
        conv.call_args_list[0].kwargs["weight"], layer.q_conv1d.weight[128:, 0]
    )


@pytest.mark.parametrize("backend", ["auto", "fla"])
@pytest.mark.parametrize("lower_bound", [-5.0, None])
def test_kda_backends_match_reference_on_cpu(attention, monkeypatch, backend, lower_bound):
    """Run both entry points with PyTorch equivalents of the two FLA kernels."""
    host_offsets = []

    def conv(x, weight, cu_seqlens, activation, **kwargs):
        assert activation is None
        if backend == "fla":
            assert kwargs["backend"] == "triton"
            host_offsets.append(kwargs["cu_seqlens_cpu"])
        values = []
        for segment in x.split(cu_seqlens.diff().tolist(), dim=1):
            y = torch.nn.functional.conv1d(
                segment.transpose(1, 2), weight.unsqueeze(1),
                padding=weight.size(1) - 1, groups=x.size(-1),
            )
            values.append(y[..., :segment.size(1)].transpose(1, 2))
        return torch.cat(values, dim=1), None

    def chunk(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, **kwargs):
        if backend == "fla":
            assert kwargs["disable_recompute"] is True
            assert all(x is kwargs["cu_seqlens_cpu"] for x in host_offsets)
            torch.testing.assert_close(kwargs["cu_seqlens_cpu"], cu_seqlens)
        assert kwargs["use_beta_sigmoid_in_kernel"] is False
        assert kwargs["use_qk_l2norm_in_kernel"] is True
        g = naive_kda_lowerbound_gate(g, A_log, dt_bias, kwargs["lower_bound"])
        lengths = cu_seqlens.diff().tolist()
        inputs = (l2norm(q), l2norm(k), v, g, beta)
        segments = zip(*(x.split(lengths, dim=1) for x in inputs))
        outputs = [naive_recurrent_kda(*segment)[0] for segment in segments]
        return torch.cat(outputs, dim=1), None

    monkeypatch.setenv("TORCHTURBO_GLM5_KDA_CONV", "varlen")
    monkeypatch.setitem(
        sys.modules, "fla.modules.convolution", SimpleNamespace(causal_conv1d=conv)
    )
    monkeypatch.setitem(sys.modules, "fla.ops.kda", SimpleNamespace(chunk_kda=chunk))
    turbo_ops.get_or_create_ops(device_runtime=CpuRuntime())
    attention.config.linear_lower_bound = lower_bound
    hidden = torch.randn(2, 8, 8, requires_grad=True)
    segments = [[(0, 3), (5, 8)], [(1, 4)]]
    expected = attention(hidden, segments=segments)
    attention.config.kda_backend = backend
    actual = checkpoint(npu._kda_forward, attention, hidden, segments, use_reentrant=False)
    torch.testing.assert_close(actual, expected)
    inputs = (hidden, *attention.parameters())
    grad = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
    )


@pytest.mark.parametrize(
    "backend, impl", [("fla", None), ("auto", "fla_kda"), ("auto", "ascendc_kda")]
)
def test_npu_kda_matches_explicit_qk_norm_and_recompute(backend, impl):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")
    chunk = pytest.importorskip("fla.ops.kda").chunk_kda
    if impl == "ascendc_kda":
        pytest.importorskip("fla_npu.ops.ascendc")
    from torchturbo.runtime.npu import NpuRuntime

    if impl is not None:
        turbo_ops.get_or_create_ops(device_runtime=NpuRuntime(), overrides={"kda": impl})
    torch.manual_seed(42)
    shape = (1, 256, 4, 128)
    q, k, v, gate = [
        torch.randn(shape, device="npu", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(4)
    ]
    beta = torch.rand(shape[:-1], device="npu", dtype=q.dtype, requires_grad=True)
    a_log = torch.zeros(4, device="npu", requires_grad=True)
    bias = torch.zeros(4 * 128, device="npu", requires_grad=True)
    inputs = (q, k, v, gate, beta, a_log, bias)
    cu_cpu = torch.tensor([0, 97, 256], dtype=torch.int64)
    params = build_packed_params(cu_cpu, chunk_sizes=(), device=q.device)
    cu = params.cu_seqlens
    expected, _ = chunk(
        q=l2norm(q.float()).to(q.dtype), k=l2norm(k.float()).to(k.dtype),
        v=v, g=gate, beta=beta, A_log=a_log, dt_bias=bias, cu_seqlens=cu,
        use_beta_sigmoid_in_kernel=False,
        use_qk_l2norm_in_kernel=False, use_gate_in_kernel=True,
        safe_gate=True, lower_bound=-5.0, disable_recompute=False,
    )
    actual = checkpoint(
        npu._npu_chunk_kda,
        q.flatten(2), k.flatten(2), v.flatten(2), gate, beta, a_log, bias, -5.0,
        backend=backend, cu_seqlens=cu, cu_seqlens_cpu=cu_cpu, use_reentrant=False,
    )
    grad = torch.randn_like(expected)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
        atol=2e-2, rtol=2e-2,
    )
