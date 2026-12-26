"""Compare the training projections with BF16 on the same device."""

import copy
import importlib
import os
from dataclasses import fields
from importlib.util import find_spec

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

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


@pytest.mark.skipif(
    int(os.getenv("WORLD_SIZE", "1")) not in (2, 4, 8, 16, 32, 64, 128, 256),
    reason="Run with torchrun using a supported EP group size",
)
@pytest.mark.parametrize("format", ["hif8", "e4m3"])
def test_ep_fusion_matches_unfused_block(npu_shmem_env, monkeypatch, format):
    """Compare the whole routed MLP, including dX, dW, router gradients and replay."""
    import torch_npu

    from torchturbo.models.modules.moe.module import ModuleSpec
    from torchturbo.models.modules.moe.moe_layer import MoELayer, MoESubmodules

    runtime, group = npu_shmem_env
    if not find_spec("torchao_ascend") or os.getenv("HCCL_OP_EXPANSION_MODE", "AI_CPU").upper() != "AI_CPU":
        pytest.skip("Requires the Ascend training backend and AI_CPU communication")
    if not torch.npu.get_device_name().startswith("Ascend950") or not torch.version.cann.startswith("9.3."):
        pytest.skip("Requires Ascend 950 with CANN 9.3")
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=runtime)
    rank = dist.get_rank(group)
    size = dist.get_world_size(group)
    local_experts = 16 if size == 2 and format == "e4m3" else min(32, 256 // size)
    torch.manual_seed(458 + rank)
    config = MoEConfig(
        hidden_size=2048, moe_ffn_hidden_size=512, gated_linear_unit=True, activation_func=F.silu,
        expert_model_parallel_size=size, num_moe_experts=local_experts * size, moe_router_topk=8,
    )
    spec = MoESubmodules(experts=ModuleSpec(module=GroupedMLP))
    block = MoELayer(config, group, spec).to("npu", torch.bfloat16)
    with torch.no_grad():
        for weight in block.parameters():
            weight.normal_(0.0, 0.01)
        dist.broadcast(block.router.weight, 0)
    keys = set(block.state_dict())
    policy = QuantizationConfig(enabled=True, format=format, linear=False)
    apply_quantization(block, policy)
    assert block.token_dispatcher.fused_experts is None
    x = torch.randn(1, 4096 + rank, 2048, device="npu", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x) * 1e-5

    def run():
        block.zero_grad(set_to_none=True)
        x.grad = None
        y = checkpoint(lambda inputs: block(inputs)[0], x, use_reentrant=True)
        y.backward(grad)
        return [y.detach(), x.grad, *(p.grad for p in block.parameters())]

    expected = run()
    from torchturbo.quantization import hif8, mxfp8

    selected, other = (mxfp8, hif8) if format == "e4m3" else (hif8, mxfp8)
    assert other.enable_ep_fusion(block) == 0
    assert selected.enable_ep_fusion(block) == 1
    assert set(block.state_dict()) == keys
    assert block.token_dispatcher.fused_experts is not None
    permute_flags = []
    modes = []
    dispatch = torch_npu.npu_alltoallv_quant_gmm

    def record_dispatch(*args, **kwargs):
        permute_flags.append(kwargs["permute_out_flag"])
        modes.append((kwargs["gmm_x_quant_mode"], kwargs["gmm_weight_quant_mode"]))
        return dispatch(*args, **kwargs)

    monkeypatch.setattr(torch_npu, "npu_alltoallv_quant_gmm", record_dispatch)
    actual = run()
    assert permute_flags == [False, True, True]
    mode = 6 if format == "e4m3" else 1
    assert modes == [(mode, mode)] * 3
    assert block.token_dispatcher.global_counts is None
    for result, ref in zip(actual, expected, strict=True):
        error = (result.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
        assert error.item() < 0.06
