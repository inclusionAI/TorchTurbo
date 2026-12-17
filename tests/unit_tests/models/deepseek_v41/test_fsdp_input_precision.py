"""Characterize FP32 side inputs at a real FSDP2 boundary."""


import sys

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint


class _Producer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.weight).float() * 1.0001


class _Consumer(nn.Module):
    def __init__(self, recompute: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.recompute = recompute
        self.observed = None

    def forward(self, side: torch.Tensor) -> torch.Tensor:
        self.observed = side.detach().clone()
        if self.recompute:
            return checkpoint(self.loss, side, use_reentrant=False)
        return self.loss(side)

    def loss(self, side: torch.Tensor) -> torch.Tensor:
        return ((side.float() - 1) * self.weight.float()).square().sum()


@pytest.fixture
def mesh(tmp_path, monkeypatch):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Real CPU FSDP2 requires a PyTorch build with Gloo.")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'gloo'}", rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("recompute", [False, True], ids=["eager", "non-reentrant"])
@pytest.mark.parametrize("cast_inputs", [True, False], ids=["community-policy", "fp32-reference"])
def test_real_fsdp_forward_side_input(mesh, recompute: bool, cast_inputs: bool, record_property) -> None:
    producer = _Producer()
    consumer = _Consumer(recompute)
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True,
    )
    fully_shard(producer, mesh=mesh, mp_policy=policy)
    fully_shard(
        consumer,
        mesh=mesh,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=policy.param_dtype,
            reduce_dtype=policy.reduce_dtype,
            cast_forward_inputs=cast_inputs,
        ),
    )
    side = producer(torch.ones(1))
    expected_side = torch.tensor([1.0001], dtype=torch.float32)
    torch.testing.assert_close(side, expected_side, rtol=0, atol=0)
    loss = consumer(side)
    loss.backward()
    observed = expected_side.bfloat16() if cast_inputs else expected_side
    torch.testing.assert_close(consumer.observed, observed, rtol=0, atol=0)
    torch.testing.assert_close(loss, (observed.float() - 1).square().sum(), rtol=0, atol=0)
    grad = producer.weight.grad.full_tensor()
    assert torch.isfinite(grad).all()
    record_property("consumer_dtype", str(consumer.observed.dtype))
    record_property("consumer_value", consumer.observed.item())
    record_property("loss", loss.item())
    record_property("producer_grad", grad.item())
    if cast_inputs:
        assert torch.count_nonzero(grad) == 0
    else:
        assert torch.count_nonzero(grad) == 1
