"""NPU compact dispatch keeps dense-path values and probability gradients."""

import importlib

import pytest
import torch
import torch.distributed as dist

from torchturbo.ops import OpPolicy, get_or_create_ops
from torchturbo.runtime import is_npu_available
from torchturbo.runtime.npu import NpuRuntime

pytestmark = pytest.mark.skipif(not is_npu_available(), reason="NPU is unavailable")


@pytest.fixture
def dispatcher(tmp_path, monkeypatch):
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    torch.npu.set_device(0)
    dist.init_process_group("hccl", init_method=f"file://{tmp_path / 'group'}", rank=0, world_size=1)
    try:
        yield get_or_create_ops(device_runtime=NpuRuntime(), default_policy=OpPolicy.AUTO)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("frozen_tokens", [False, True])
def test_compact_dispatch_matches_native_forward_and_backward(
    dispatcher, empty, dtype, ids_dtype, frozen_tokens,
):
    length = 0 if empty else 7
    ids = torch.tensor(
        [[15, 0, 4, 8], [4, 8, 15, 0], [8, 15, 0, 4]], device="npu",
    ).repeat(3, 1)[:length].to(ids_dtype)
    x = (torch.arange(length * 16, device="npu").reshape(length, 16) % 7 - 3).to(dtype)
    x = x[:, ::2].requires_grad_(not frozen_tokens)
    weights = (torch.arange(length * 8, device="npu").reshape(length, 8) % 4 / 8)[:, ::2].requires_grad_()
    ref_x = x.detach().clone().requires_grad_(not frozen_tokens)
    ref_weights = weights.detach().clone().requires_grad_()
    dense = torch.zeros(length, 16, device="npu").scatter(1, ids, ref_weights)
    mask = torch.zeros_like(dense, dtype=torch.bool).scatter_(1, ids, True)
    dtoh_stream = dispatcher.device_runtime.new_stream()
    compact = dispatcher.hybrid_ep_dispatch(
        x, ids, weights, dist.group.WORLD, 16, 4,
        dtoh_stream=dtoh_stream, impl="npu_hybrid_ep_dispatch",
    )
    reference = dispatcher.hybrid_ep_dispatch(
        ref_x, mask, dense, dist.group.WORLD, 16, 4,
        dtoh_stream=dtoh_stream, impl="torch_hybrid_ep_dispatch",
    )
    for actual, expected in zip(compact[:3], reference[:3], strict=True):
        # Counts stay on device for the NPU backend but land on CPU for torch.
        # Counts keep the expert-ids dtype (int32), so widen to the int64 reference before comparing.
        torch.testing.assert_close(
            actual.to(device="cpu", dtype=expected.dtype), expected.to("cpu"),
        )
    output = dispatcher.hybrid_ep_combine(
        (compact[0] * compact[1][:, None]).to(dtype), compact[3], impl="npu_hybrid_ep_combine",
    )
    expected = dispatcher.hybrid_ep_combine(
        (reference[0] * reference[1][:, None]).to(dtype), reference[3], impl="torch_hybrid_ep_combine",
    )
    torch.testing.assert_close(output, expected)
    output.float().square().sum().backward()
    expected.float().square().sum().backward()
    torch.testing.assert_close(weights.grad, ref_weights.grad)
    if not frozen_tokens:
        torch.testing.assert_close(x.grad, ref_x.grad)


@pytest.mark.parametrize("num_experts", [4, 192, 1024])
@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
def test_route_histogram_impls_are_bitwise_identical(dispatcher, num_experts, ids_dtype):
    native = dispatcher.get_impl("hybrid_ep_dispatch", impl="torch_hybrid_ep_dispatch")
    npu = dispatcher.get_impl("hybrid_ep_dispatch", impl="npu_hybrid_ep_dispatch")
    torch.manual_seed(0)
    for length in (0, 1, 33, 131072):
        ids = torch.randint(0, num_experts, (length,), device="npu", dtype=ids_dtype)
        if length:
            ids[::7] = -1
        valid = ids[ids >= 0]
        reference = ids.new_zeros(num_experts)
        if valid.numel():
            reference = torch.bincount(valid.long(), minlength=num_experts).to(ids_dtype)
        expected = native._route_histogram(ids, num_experts)
        actual = npu._route_histogram(ids, num_experts)
        assert actual.dtype == expected.dtype == ids_dtype
        torch.testing.assert_close(expected, reference)
        torch.testing.assert_close(actual, expected)



# Adversarial distributions: steering must not leak -1s into expert 0 or miscount tail padding.
def _histogram_pattern_ids(name, length, num_experts, dtype):
    if name == "uniform":
        ids = torch.randint(0, num_experts, (length,))
    elif name == "only_zero":
        ids = torch.zeros(length, dtype=torch.long)
    elif name == "only_last":
        ids = torch.full((length,), num_experts - 1, dtype=torch.long)
    elif name == "all_invalid":
        ids = torch.full((length,), -1, dtype=torch.long)
    elif name == "extremes":
        ids = torch.where(torch.arange(length) % 2 == 0, 0, num_experts - 1)
    else:
        raise ValueError(name)
    ids = ids.to(device="npu", dtype=dtype)
    if length and name != "all_invalid":
        # Punch invalid routes into the pattern so bin-zero steering runs alongside real expert-0 routes.
        ids[:: 7 if name == "uniform" else 3] = -1
    return ids


@pytest.mark.parametrize("num_experts", [4, 1000, 1025])
@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
def test_route_histogram_matches_bincount_reference(dispatcher, num_experts, ids_dtype):
    """Both implementations must reproduce bincount of the valid ids across tile and grid boundaries."""
    native = dispatcher.get_impl("hybrid_ep_dispatch", impl="torch_hybrid_ep_dispatch")
    npu = dispatcher.get_impl("hybrid_ep_dispatch", impl="npu_hybrid_ep_dispatch")
    torch.manual_seed(0)
    patterns = ("uniform", "only_zero", "only_last", "all_invalid", "extremes")
    for length in (0, 1, 33, 1023, 1024, 1025, 131072, 524289):
        for name in patterns:
            ids = _histogram_pattern_ids(name, length, num_experts, ids_dtype)
            valid = ids[ids >= 0]
            reference = ids.new_zeros(num_experts)
            if valid.numel():
                reference = torch.bincount(valid.long(), minlength=num_experts).to(ids_dtype)
            expected = native._route_histogram(ids, num_experts)
            actual = npu._route_histogram(ids, num_experts)
            assert expected.dtype == actual.dtype == ids_dtype
            torch.testing.assert_close(expected, reference)
            torch.testing.assert_close(actual, reference)
