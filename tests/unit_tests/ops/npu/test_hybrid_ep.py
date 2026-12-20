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
@pytest.mark.parametrize("frozen_tokens", [False, True])
def test_compact_dispatch_matches_native_forward_and_backward(dispatcher, empty, dtype, frozen_tokens):
    length = 0 if empty else 7
    ids = torch.tensor([[15, 0, 4, 8], [4, 8, 15, 0], [8, 15, 0, 4]], device="npu").repeat(3, 1)[:length]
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
        torch.testing.assert_close(actual.to("cpu"), expected.to("cpu"))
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
