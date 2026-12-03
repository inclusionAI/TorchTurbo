"""MoonEP replica weights, owner gradients, and communication buffers."""

import importlib
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.multiprocessing.reductions import StorageWeakRef

from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.moe_layer import MoELayer, MoERuntimeInputs, MoESubmodules
from torchturbo.models.modules.moe.virtual_expert_load_balancer import VirtualExpertLoadBalancer
from torchturbo.ops import OpPolicy, get_or_create_ops
from torchturbo.runtime import get_device_runtime
from torchturbo.runtime.cpu import CpuRuntime
from tests.models.moonep_cpu_test_ops import use_mirrored_experts


@pytest.fixture
def edp_mesh(tmp_path, monkeypatch):
    if not dist.is_gloo_available():
        pytest.skip("CPU FSDP tests require Gloo")
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=(tmp_path / "edp").as_uri(), rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1,), mesh_dim_names=("edp",))
    finally:
        dist.destroy_process_group()


@pytest.fixture
def mirrored_ep(edp_mesh, monkeypatch):
    """Emulate rank zero with a peer that owns two identical copies of its FC weights."""
    runtime = CpuRuntime()
    ep_group = SimpleNamespace(group_name="mirrored-ep")
    monkeypatch.setattr(importlib.import_module("torchturbo.runtime.runtime"), "_SELECTED_RUNTIME", runtime)
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    world_size, rank = dist.get_world_size, dist.get_rank
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2 if group is ep_group else world_size(group))
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0 if group is ep_group else rank(group))
    all_gather, all_to_all = dist.all_gather_into_tensor, dist.all_to_all_single

    def gather_counts(output_tensor, input_tensor, group=None, async_op=False):
        if group is not ep_group:
            return all_gather(output_tensor, input_tensor, group, async_op)
        local, peer = output_tensor.view(2, -1).unbind()
        local.copy_(input_tensor)
        peer.copy_(input_tensor.roll(len(input_tensor) // 2))

    def exchange(output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False):
        if group is not ep_group:
            return all_to_all(output, input, output_split_sizes, input_split_sizes, group, async_op)
        output.copy_(input)

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather_counts)
    monkeypatch.setattr(dist, "all_to_all_single", exchange)
    dispatcher = get_or_create_ops(device_runtime=runtime, default_policy=OpPolicy.NATIVE)
    use_mirrored_experts(monkeypatch, dispatcher)

    try:
        yield ep_group
    finally:
        VirtualExpertLoadBalancer.finalize()


def _reference(tokens, state, padding):
    fc1 = state["experts.fc1_linear.weight"].reshape(2, 2, 3)
    fc2 = state["experts.fc2_linear.weight"].reshape(2, 3, 2)
    all_outputs = torch.stack([F.gelu(tokens @ w1) @ w2 for w1, w2 in zip(fc1, fc2)], dim=-2)
    logits = F.linear(tokens, state["router.weight"])
    scores, ids = logits.topk(2, dim=-1)
    # Logical experts 2 and 3 have the same weights as 0 and 1 on the mirrored peer.
    indices = (ids % 2).unsqueeze(-1).expand_as(all_outputs)
    output = (all_outputs.gather(-2, indices) * scores.softmax(-1).unsqueeze(-1)).sum(-2)
    return output.masked_fill(padding.unsqueeze(-1), 0)


def _full_tensor(value):
    return value.full_tensor() if isinstance(value, DTensor) else value


def _compare_backward(layer, state, values, padding):
    inputs = torch.tensor(values, requires_grad=True)
    ref_inputs = inputs.detach().clone().requires_grad_()
    mask = torch.tensor(padding)
    layer.set_runtime_inputs(MoERuntimeInputs(padding_mask=mask))
    output, _ = layer(inputs)
    expected = _reference(ref_inputs, state, mask)
    torch.testing.assert_close(output, expected)

    output.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(inputs.grad, ref_inputs.grad)
    for name, parameter in layer.named_parameters():
        torch.testing.assert_close(_full_tensor(parameter.grad), state[name].grad)


def _compare_training_step(layer, state, values, padding):
    reference_optimizer = torch.optim.SGD(state.values(), lr=0.05)
    reference_optimizer.zero_grad(set_to_none=True)
    _compare_backward(layer, state, values, padding)
    torch.optim.SGD(layer.parameters(), lr=0.05).step()
    reference_optimizer.step()
    torch.testing.assert_close({name: _full_tensor(value) for name, value in layer.state_dict().items()}, state)


def _make_layer(group, seed, *, router_weights=((1., 0.), (-1., 0.), (0., 1.), (0., -1.))):
    config = MoEConfig(
        hidden_size=2, moe_ffn_hidden_size=3, num_moe_experts=4, expert_model_parallel_size=2,
        moe_router_topk=2, moe_token_dispatcher_type="flex", moe_virtual_expert_load_balance=True,
    )
    submodules = MoESubmodules(experts=GroupedMLP)
    layer = MoELayer(config, group, submodules=submodules)
    generator = torch.Generator().manual_seed(seed)
    state = {
        "router.weight": torch.tensor(router_weights),
        "experts.fc1_linear.weight": torch.randn(4, 3, generator=generator),
        "experts.fc2_linear.weight": torch.randn(6, 2, generator=generator),
    }
    for value in state.values():
        value.requires_grad_()
    layer.load_state_dict(state)
    return layer, state


def test_moonep_rejects_unwrapped_experts(mirrored_ep):
    layer, _ = _make_layer(mirrored_ep, seed=5)
    with pytest.raises(RuntimeError, match="MoonEP requires FSDP2-wrapped experts"):
        layer(torch.ones(1, 1, 2))


def test_finalize_releases_communication_buffers_while_layer_is_alive(mirrored_ep, edp_mesh, monkeypatch):
    runtime = get_device_runtime()
    allocate = runtime.allocate_communication_buffer
    buffers = []

    def track_buffer(numel, *, peer_access=True, **kwargs):
        buffer, handle = allocate(numel, peer_access=peer_access, **kwargs)
        if peer_access:
            buffers.append(StorageWeakRef(buffer.untyped_storage()))
        return buffer, handle

    monkeypatch.setattr(runtime, "allocate_communication_buffer", track_buffer)
    layer, _ = _make_layer(mirrored_ep, seed=5)
    fully_shard(layer.experts, mesh=edp_mesh, reshard_after_forward=True)
    with torch.no_grad():
        layer(torch.ones(1, 1, 2))
    assert any(not buffer.expired() for buffer in buffers)

    VirtualExpertLoadBalancer.finalize()
    assert all(buffer.expired() for buffer in buffers)


@pytest.mark.parametrize("frozen", ["fc1_linear", "fc2_linear"])
def test_freezing_one_projection_preserves_other_gradients(mirrored_ep, edp_mesh, frozen):
    layer, state = _make_layer(mirrored_ep, seed=5)
    name = f"experts.{frozen}.weight"
    layer.get_parameter(name).requires_grad_(False)
    state[name].requires_grad_(False)
    fully_shard(layer.experts, mesh=edp_mesh, reshard_after_forward=True)

    _compare_backward(
        layer, state, [[[2., -1.], [-3., 2.], [1., 0.25]]], [[False, False, False]],
    )
    assert layer.get_parameter(name).grad is None


def test_owner_gradients_accumulate_across_changing_replica_routes(mirrored_ep, edp_mesh):
    layer, state = _make_layer(
        mirrored_ep, seed=5, router_weights=((-2., -1.), (-1., 2.), (2., 1.), (1., -2.)),
    )
    fully_shard(layer.experts, mesh=edp_mesh, reshard_after_forward=True)
    # The three microbatches select experts (2, 3), (1, 2), and (0, 1).
    for token in ([0.5, 0.], [0., 0.5], [-0.5, 0.]):
        _compare_backward(layer, state, [[token]], [[False]])


def test_virtual_experts_train_and_resume_from_owner_weights(mirrored_ep, edp_mesh, tmp_path):
    layer, state = _make_layer(mirrored_ep, seed=56)
    fully_shard(layer.experts, mesh=edp_mesh, reshard_after_forward=True)
    _compare_training_step(
        layer, state, [[[2., -1.], [-1., 2.]], [[1., 3.], [-2., -1.]]],
        [[False, True], [False, False]],
    )

    checkpoint = tmp_path / "model.pt"
    torch.save({name: _full_tensor(value) for name, value in layer.state_dict().items()}, checkpoint)
    resumed = MoELayer(layer.config, mirrored_ep, submodules=MoESubmodules(experts=GroupedMLP))
    resumed.load_state_dict(torch.load(checkpoint, weights_only=True))
    fully_shard(resumed.experts, mesh=edp_mesh, reshard_after_forward=True)
    _compare_training_step(resumed, state, [[[1., -0.5], [-2., 0.25], [-1., -3.]]], [[False, False, True]])


def test_two_layers_apply_their_own_replica_weights_in_backward(mirrored_ep, edp_mesh):
    first, first_state = _make_layer(mirrored_ep, seed=5)
    second, second_state = _make_layer(mirrored_ep, seed=8)
    for layer in (first, second):
        fully_shard(layer.experts, mesh=edp_mesh, reshard_after_forward=True)
    x = torch.tensor([[[2., -1.], [-3., 2.], [1., 0.25]]], requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    mask = torch.zeros(x.shape[:2], dtype=torch.bool)
    hidden, _ = first(x)
    output, _ = second(hidden)
    expected = _reference(_reference(ref_x, first_state, mask), second_state, mask)
    torch.testing.assert_close(output, expected)

    output.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, ref_x.grad)
    for layer, state in ((first, first_state), (second, second_state)):
        for name, parameter in layer.named_parameters():
            torch.testing.assert_close(_full_tensor(parameter.grad), state[name].grad)
