"""NPU process group and runtime shared by SHMEM tests."""

import os
from datetime import timedelta

import pytest
import torch.distributed as dist

from torchturbo.runtime import get_device_runtime, is_npu_available


@pytest.fixture(scope="session")
def npu_shmem_env(tmp_path_factory):
    if not is_npu_available():
        pytest.skip("requires Ascend NPU")
    runtime = get_device_runtime()
    runtime.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    owns_group = not dist.is_initialized()
    if owns_group:
        timeout = timedelta(minutes=5)
        if "RANK" in os.environ:
            dist.init_process_group("hccl", timeout=timeout)
        else:
            rendezvous = tmp_path_factory.mktemp("npu_shmem") / "rendezvous"
            dist.init_process_group("hccl", init_method=rendezvous.as_uri(), rank=0, world_size=1, timeout=timeout)
    try:
        yield runtime, dist.group.WORLD
    finally:
        runtime.shmem.release_unused()
        if owns_group:
            dist.destroy_process_group()
