"""Compare distributed MoonEP training to AllToAll dispatch to the expert owners."""

from dataclasses import dataclass, replace

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig
from torchturbo.engine.model_fqn import build_model_fqn_map
from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.moe_layer import MoELayer, MoERuntimeInputs, MoESubmodules
from torchturbo.parallel import FSDPParallelPlan, FSDPPlanSpec
from torchturbo.runtime import DeviceRuntime


def _training_layers(mesh, runtime, checkpoint, reentrant):
    group = mesh["ep"].get_group()
    edp_mesh = mesh["edp"]
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    torch.manual_seed(172 + rank)  # Experts differ across EP and match their EDP replicas.
    config = MoEConfig(
        hidden_size=8, moe_ffn_hidden_size=4, num_moe_experts=2 * size,
        expert_model_parallel_size=size, moe_router_topk=2, moe_router_dtype="fp32",
        gated_linear_unit=True, activation_func=torch.nn.functional.silu,
    )
    submodules = MoESubmodules(experts=GroupedMLP)
    reference = MoELayer(config, group, submodules=submodules).to(runtime.device)
    moon_config = replace(config, moe_token_dispatcher_type="flex", moe_virtual_expert_load_balance=True)
    moon = MoELayer(moon_config, group, submodules=submodules).to(runtime.device)
    with torch.no_grad():
        for parameter in reference.experts.parameters():
            parameter.normal_(std=0.2)
        # Positive tokens select rank zero's experts. Negative tokens select the last rank's experts.
        scores = torch.linspace(0.2, -0.2, config.num_moe_experts, device=runtime.device)
        reference.router.weight.copy_(scores[:, None].expand_as(reference.router.weight))
    moon.load_state_dict(reference.state_dict())

    if checkpoint is not None:
        backend = FSDP2Backend(
            EngineConfig(activation_checkpointing=ActivationCheckpointingConfig(use_reentrant=reentrant)),
            runtime,
        )
        plan = FSDPParallelPlan(plan={checkpoint: FSDPPlanSpec(activation_checkpoint=True)})
        resolved = backend._compile_parallel_plan(plan, None, build_model_fqn_map(moon))
        backend._apply_activation_checkpointing(moon, resolved)
    dtype = torch.bfloat16 if edp_mesh.size() > 1 else torch.float32
    policy = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32, cast_forward_inputs=False)
    fully_shard(moon.experts, mesh=edp_mesh, mp_policy=policy)
    # The EP-only case compares each rank's local router update.
    fully_shard(moon, mesh=mesh if edp_mesh.size() > 1 else edp_mesh)
    reference.experts.to(dtype)

    torch.manual_seed(417 + dist.get_rank())
    return moon, reference


def _tolerances(dtype):
    return {"atol": 2e-6, "rtol": 2e-5} if dtype == torch.float32 else {"atol": 3e-3, "rtol": 3e-2}


@dataclass
class _Microbatch:
    x: torch.Tensor
    ref_x: torch.Tensor
    loss: torch.Tensor
    ref_loss: torch.Tensor


def _forward_microbatch(moon, reference, mesh, token_signs):
    # Each sign selects the first (+) or last (-) owner's two experts.
    ep_rank = mesh["ep"].get_local_rank()
    weight = next(reference.experts.parameters())
    signs = weight.new_tensor(token_signs[ep_rank])
    values = weight.new_empty(1, len(signs), reference.config.hidden_size).uniform_(1, 2)
    x = (values * signs.view(1, -1, 1)).requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    padding = (torch.arange(len(signs), device=x.device) % 3 == 2).unsqueeze(0)
    moon.set_runtime_inputs(MoERuntimeInputs(padding_mask=padding))

    # Top-2 routing across two EP ranks gives each rank one row per source token.
    expected_rows = sum(len(batch) for batch in token_signs)

    def check_load(_experts, args):
        assert args[0].shape[0] == expected_rows

    with moon.experts.register_forward_pre_hook(check_load):
        actual = moon(x)[0]
    expected = reference(ref_x)[0].masked_fill(padding.unsqueeze(-1), 0)
    torch.testing.assert_close(actual, expected, **_tolerances(x.dtype))
    return _Microbatch(x, ref_x, actual.square().sum(), expected.square().sum())


def _check_training_step(moon, reference, mesh, microbatches):
    edp_mesh = mesh["edp"]
    tolerance = _tolerances(microbatches[0].x.dtype)
    for batch in microbatches:
        torch.testing.assert_close(batch.x.grad, batch.ref_x.grad, **tolerance)
    reference_parameters = dict(reference.named_parameters())
    for name, param in moon.named_parameters():
        expected_grad = reference_parameters[name].grad
        assert param.grad is not None and expected_grad is not None, name
        if edp_mesh.size() > 1:
            # FSDP averages expert gradients over EDP and replicated router gradients over the world.
            replicas = edp_mesh.get_group() if name.startswith("experts.") else dist.group.WORLD
            dist.all_reduce(expected_grad, group=replicas)
            expected_grad.div_(dist.get_world_size(replicas))
        torch.testing.assert_close(param.grad.full_tensor(), expected_grad, check_dtype=False, **tolerance)

    torch.optim.SGD(moon.parameters(), lr=0.05).step()
    torch.optim.SGD(reference.parameters(), lr=0.05).step()
    for name, param in moon.named_parameters():
        torch.testing.assert_close(param.full_tensor(), reference_parameters[name], check_dtype=False, **tolerance)


def check_joint_backward(
    mesh: DeviceMesh, runtime: DeviceRuntime, *, checkpoint: str | None = None, reentrant: bool = False,
) -> None:
    """Two outstanding forwards, with different owners, backpropagate through their own routes."""
    moon, reference = _training_layers(mesh, runtime, checkpoint, reentrant)
    first = _forward_microbatch(moon, reference, mesh, [[1, 1, 1], [1, 1, 1, 1]])
    second = _forward_microbatch(moon, reference, mesh, [[], [-1, -1, -1, -1]])

    (first.loss + second.loss).backward()
    (first.ref_loss + second.ref_loss).backward()
    _check_training_step(moon, reference, mesh, (first, second))


def check_gradient_accumulation(
    mesh: DeviceMesh, runtime: DeviceRuntime, *, checkpoint: str | None = None, reentrant: bool = False,
) -> None:
    """Deferred EDP synchronization includes both backwards, including overlapping owners."""
    moon, reference = _training_layers(mesh, runtime, checkpoint, reentrant)
    moon.set_requires_gradient_sync(False)
    first = _forward_microbatch(moon, reference, mesh, [[1, 1, 1], [1, 1, 1, 1]])
    first.loss.backward()

    moon.set_requires_gradient_sync(True)
    second = _forward_microbatch(moon, reference, mesh, [[], [1, -1, -1, -1]])
    second.loss.backward()

    (first.ref_loss + second.ref_loss).backward()
    _check_training_step(moon, reference, mesh, (first, second))
