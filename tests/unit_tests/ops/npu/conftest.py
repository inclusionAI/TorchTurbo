import pytest

from unit_tests.runtime.npu_shmem_fixtures import npu_shmem_env
from torchturbo.ops import OpDispatcher, OpPolicy
from torchturbo.ops.registry import registry


@pytest.fixture(scope="session")
def shmem_ops(npu_shmem_env):
    runtime, group = npu_shmem_env
    return OpDispatcher(device_runtime=runtime, registry=registry, default_policy=OpPolicy.AUTO), group
