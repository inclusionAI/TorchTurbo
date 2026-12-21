"""Check node-shared BF16 tables through the existing DCP manager."""

from datetime import timedelta
import sys

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.device_mesh import init_device_mesh

from torchturbo.engine.backends.fsdp2.checkpoint.dcp import DcpCheckpoint

from .test_frozen_host_lookup import make_host_table


def _dcp_worker(rank, world_size, root, restore, config):
    mode = "restore" if restore else "save"
    dist.init_process_group(
        "gloo", init_method=(root / mode).as_uri(), rank=rank, world_size=world_size,
        timeout=timedelta(seconds=45),
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("edp",))
        checkpoint = DcpCheckpoint(0, 1, mesh)
        logical = torch.arange(21, dtype=torch.bfloat16).reshape(7, 3)
        table = make_host_table(config, 7, 3)
        table.weight.directory = root
        checkpoint_path = str(root / "dcp")
        if not restore:
            chunks = logical.split((4, 3))
            table.weight.load_((4, 3), lambda i, target: target.copy_(chunks[i]))
            checkpoint.save_model(table, checkpoint_path)
            return
        checkpoint.load_model(table, checkpoint_path)
        assert not table.weight.requires_grad and table.weight.is_shared()
        assert table.weight.shard_sizes == (4, 3)
        torch.testing.assert_close(table.weight, logical, atol=0, rtol=0)
        metadata = FileSystemReader(checkpoint_path).read_metadata().state_dict_metadata
        assert metadata["model.weight"].size == (7, 3)
        assert sorted(tuple(chunk.offsets) for chunk in metadata["model.weight"].chunks) == [(0, 0), (4, 0)]
        keys = torch.tensor([0, 6, 6, 3])
        torch.testing.assert_close(table(keys), logical[keys], atol=0, rtol=0)
        wrong_shape = make_host_table(config, 6, 3)
        with pytest.raises(ValueError, match="CPU checkpoint shape mismatch"):
            checkpoint.load_model(wrong_shape, checkpoint_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_dcp_restores_frozen_node_tables_in_fresh_processes(world_size, tmp_path, monkeypatch, config):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    torch.multiprocessing.spawn(_dcp_worker, (world_size, tmp_path, False, config), nprocs=world_size)
    torch.multiprocessing.spawn(_dcp_worker, (world_size, tmp_path, True, config), nprocs=world_size)
