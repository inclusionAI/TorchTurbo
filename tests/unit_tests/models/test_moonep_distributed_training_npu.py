"""MoonEP training on Ascend with real HybridEP and SHMEM providers under torchrun."""

import importlib
import os

import pytest
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from unit_tests.models.moonep_training_reference import check_gradient_accumulation, check_joint_backward
from unit_tests.runtime.npu_shmem_fixtures import npu_shmem_env
from torchturbo.models.modules.moe.virtual_expert_load_balancer import VirtualExpertLoadBalancer
from torchturbo.ops import OpPolicy, get_or_create_ops


def _requires_ranks(count):
    size = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    return pytest.mark.skipif(size != count, reason=f"run with torchrun on {count} NPU ranks")


@pytest.fixture
def moonep_mesh(npu_shmem_env, monkeypatch):
    runtime, group = npu_shmem_env
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(
        device_runtime=runtime, default_policy=OpPolicy.NATIVE,
        overrides={
            "grouped_matmul_add": "torch_npu_grouped_matmul_add",
            "plan_virtual_expert_routes": "npu_triton_plan_virtual_expert_routes",
            "hybrid_ep_dispatch": "npu_hybrid_ep_dispatch",
            "hybrid_ep_combine": "npu_hybrid_ep_combine",
            "virtual_expert_weight_exchange": "npu_shmem_virtual_expert_weight_exchange",
            "virtual_expert_grad_reduce": "npu_shmem_virtual_expert_grad_reduce",
        },
    )
    mesh = init_device_mesh("npu", (dist.get_world_size(group) // 2, 2), mesh_dim_names=("edp", "ep"))
    yield mesh, runtime
    VirtualExpertLoadBalancer.finalize()


@_requires_ranks(2)
def test_shmem_moonep_joint_backward_after_hotspot_moves(moonep_mesh):
    mesh, runtime = moonep_mesh
    check_joint_backward(mesh, runtime)


@_requires_ranks(4)
@pytest.mark.parametrize(
    "checkpoint,reentrant", [("", False), ("experts", True)], ids=["whole-moe", "experts-reentrant"],
)
def test_shmem_moonep_checkpoint_preserves_training_step(moonep_mesh, checkpoint, reentrant):
    mesh, runtime = moonep_mesh
    check_joint_backward(mesh, runtime, checkpoint=checkpoint, reentrant=reentrant)


@_requires_ranks(4)
def test_shmem_moonep_accumulates_checkpointed_expert_gradients(moonep_mesh):
    mesh, runtime = moonep_mesh
    check_gradient_accumulation(mesh, runtime, checkpoint="experts", reentrant=True)
