"""Distributed MoonEP training with CPU operators and Gloo collectives."""

import os
import sys
from datetime import timedelta
from functools import partial

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from unit_tests.models.moonep_cpu_test_ops import use_distributed_experts
from unit_tests.models.moonep_training_reference import check_gradient_accumulation, check_joint_backward
from torchturbo.models.modules.moe.virtual_expert_load_balancer import VirtualExpertLoadBalancer
from torchturbo.ops import OpPolicy, get_or_create_ops
from torchturbo.runtime import runtime as runtime_module
from torchturbo.runtime.cpu import CpuRuntime

pytestmark = pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")


def _run_gloo_training(rank, world_size, rendezvous, check):
    torch.set_num_threads(1)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    try:
        runtime = CpuRuntime()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(runtime_module, "_SELECTED_RUNTIME", runtime)
            dispatcher = get_or_create_ops(device_runtime=runtime, default_policy=OpPolicy.NATIVE)
            use_distributed_experts(patch, dispatcher)
            mesh = init_device_mesh("cpu", (world_size // 2, 2), mesh_dim_names=("edp", "ep"))
            try:
                check(mesh, runtime)
            finally:
                VirtualExpertLoadBalancer.finalize()
    finally:
        dist.destroy_process_group()


def test_joint_backward_after_hotspot_moves_to_another_owner(tmp_path):
    mp.spawn(_run_gloo_training, args=(2, (tmp_path / "ep").as_uri(), check_joint_backward), nprocs=2)


def test_joint_backward_merging_router_weights_on_unpermute(tmp_path):
    check = partial(check_joint_backward, moe_apply_probs_on_unpermute=True)
    mp.spawn(_run_gloo_training, args=(2, (tmp_path / "ep").as_uri(), check), nprocs=2)


def test_fsdp_accumulates_microbatches_before_gradient_sync(tmp_path):
    mp.spawn(_run_gloo_training, args=(4, (tmp_path / "edp_ep").as_uri(), check_gradient_accumulation), nprocs=4)


@pytest.mark.parametrize(("checkpoint", "reentrant"), [
    pytest.param("", False, id="whole-moe-nonreentrant"),
    pytest.param("experts", True, id="experts-reentrant"),
])
def test_checkpointed_moonep_preserves_optimizer_updates(tmp_path, checkpoint, reentrant):
    check = partial(check_joint_backward, checkpoint=checkpoint, reentrant=reentrant)
    mp.spawn(_run_gloo_training, args=(4, (tmp_path / "edp_ep").as_uri(), check), nprocs=4)
