"""MoonEP operators resolve according to the Ascend runtime capabilities."""

import sys
from types import ModuleType

import pytest

from torchturbo.ops import OpDispatcher
from torchturbo.ops.registry import registry
from torchturbo.runtime.npu import NpuRuntime


@pytest.mark.parametrize("shmem,triton,cann_sort", [
    (False, True, True),
    (True, False, False),
    (True, True, False),
    (True, True, True),
], ids=["no-shmem", "no-triton", "no-cann-sort", "ascend-shmem"])
def test_dispatcher_selects_available_moonep_operations(monkeypatch, shmem, triton, cann_sort):
    runtime = NpuRuntime()
    monkeypatch.setattr(runtime.shmem, "available", lambda: shmem)
    monkeypatch.setitem(sys.modules, "triton", ModuleType("triton") if triton else None)
    extension = ModuleType("triton.language.extra.cann.extension")
    if cann_sort:
        extension.sort = sorted
    monkeypatch.setitem(sys.modules, extension.__name__, extension if triton else None)
    dispatcher = OpDispatcher(device_runtime=runtime, registry=registry)
    for op_name, provider, supported in (
        ("plan_virtual_expert_routes", "npu_triton_plan_virtual_expert_routes", shmem and triton and cann_sort),
        ("virtual_expert_weight_exchange", "npu_shmem_virtual_expert_weight_exchange", shmem and triton),
        ("virtual_expert_grad_reduce", "npu_shmem_virtual_expert_grad_reduce", shmem and triton),
    ):
        if supported:
            assert dispatcher.get_impl(op_name).op_spec().impl_name == provider
        else:
            with pytest.raises(RuntimeError, match=op_name):
                dispatcher.get_impl(op_name)
