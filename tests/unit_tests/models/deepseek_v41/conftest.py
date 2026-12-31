"""Fixed reduced text model and local tokenizer for L1 tests."""

import sys

import pytest
import torch
import torch.distributed as dist

from torchturbo.models.modules.cpu_resident import NodeSharedCPUResidentParameter

from .helpers import make_config, make_model


@pytest.fixture
def node_group(tmp_path, monkeypatch):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("The CPU Engine case requires Gloo.")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    dist.init_process_group("gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()
        NodeSharedCPUResidentParameter._node_group = None


@pytest.fixture
def model_path(tmp_path):
    return tmp_path / "source"


@pytest.fixture
def config(model_path):
    return make_config(
        model_path, rope_scaling={"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32},
    )


@pytest.fixture
def model(config):
    return make_model(config)


@pytest.fixture
def planned_moe(config, monkeypatch):
    from torchturbo.models.deepseek_v41.parallel_plan import get_parallel_plan

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    plan = get_parallel_plan()

    def replace(native, sp_group=None):
        spec = plan.match(f"layers.{native.layer_idx}.ffn")
        return spec.replace_module(
            native, hf_config=config, ep_info={"ep_size": 1, "ep_group": None},
            sp_info={"sp_group": sp_group}, **spec.module_kwargs,
        )

    return replace


@pytest.fixture
def npu_dispatcher(monkeypatch):
    """Use real dispatch and isolated plugins without requiring a device."""
    import importlib

    from torchturbo.models.deepseek_v41 import npu
    from torchturbo.ops import (
        OpBinding,
        OpDispatcher,
        OpImplKind,
        OpPolicy,
        OpRegistry,
        registry,
    )
    from torchturbo.ops.plugins import OpPluginSpec
    from torchturbo.runtime import TurboDevice
    from torchturbo.runtime.npu import NpuRuntime

    runtime = NpuRuntime()
    monkeypatch.setattr(npu, "get_device_runtime", lambda: runtime)
    OpDispatcher(device_runtime=runtime, registry=registry)

    def configure(targets, overrides=None, *, policy=OpPolicy.AUTO, kind=OpImplKind.CUSTOM):
        local = OpRegistry()
        for spec in registry.list():
            if spec.kind is OpImplKind.NATIVE:
                local.register(spec)
        bindings = [
            OpBinding(name, f"test::{name}", target, (TurboDevice.NPU,), kind=kind, priority=200)
            for name, target in targets.items()
        ]
        dispatcher = OpDispatcher(
            device_runtime=runtime, registry=local, default_policy=policy, overrides=overrides,
            plugin_specs=[OpPluginSpec("test", bindings)],
        )
        monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", dispatcher)
        return dispatcher

    return configure
