"""A local distributed job for tests that materialize node-shared tables.

Model construction is local; only materialization needs a process group.
"""

from importlib import import_module

import pytest
import torch.distributed as dist

from torchturbo.models.modules.cpu_resident import NodeSharedCPUResidentParameter

from torchturbo.ops import OpDispatcher, OpPolicy, registry
from torchturbo.runtime.cpu import CpuRuntime


@pytest.fixture(scope="module")
def cpu_ops():
    return OpDispatcher(
        device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE,
    )


@pytest.fixture(autouse=True)
def configure_cpu_ops(monkeypatch, cpu_ops):
    monkeypatch.setattr(import_module("torchturbo.ops.ops"), "_OPS", cpu_ops)


@pytest.fixture
def node_group(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    init_file = tmp_path_factory.mktemp("qwen-node-group") / "init"
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=0, world_size=1
    )
    try:
        yield
    finally:
        dist.destroy_process_group()
        NodeSharedCPUResidentParameter._node_group = None
