"""Check owner-offset CPU shards through the existing DCP manager."""

from datetime import timedelta
import sys

import pytest
from safetensors.torch import load_file, save_file
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.device_mesh import init_device_mesh

from torchturbo.engine.backends.fsdp2.checkpoint.dcp import DcpCheckpoint
from torchturbo.engine.checkpoint.distributed import collective_check
from torchturbo.models.deepseek_v41.engram.host_embedding import FrozenHostEmbedding


def _dcp_worker(rank, world_size, root, restore):
    mode = "restore" if restore else "save"
    dist.init_process_group(
        "gloo", init_method=(root / mode).as_uri(), rank=rank, world_size=world_size,
        timeout=timedelta(seconds=45),
    )
    try:
        mesh = init_device_mesh("cpu", (world_size // 2, 2), mesh_dim_names=("edp", "ep"))
        group = mesh["ep"].get_group()
        ep_rank = dist.get_rank(group)
        checkpoint = DcpCheckpoint(ep_rank, 2, mesh["edp"])
        logical = torch.arange(21, dtype=torch.bfloat16).reshape(7, 3)
        padded = torch.nn.functional.pad(logical, (0, 0, 0, 1))
        expected = padded[ep_rank * 4:(ep_rank + 1) * 4].clone()
        initial = torch.zeros_like(expected)
        table = FrozenHostEmbedding(initial, 7, group, "fixed")
        checkpoint_path = str(root / "dcp")
        if not restore:
            table.load_hf_rows(root / "source.safetensors", "engram.embed.weight")
            torch.testing.assert_close(table.weight, expected, atol=0, rtol=0)
            checkpoint.save_model(table, checkpoint_path)
            return
        checkpoint.load_model(table, checkpoint_path)
        assert not table.weight.requires_grad
        torch.testing.assert_close(table.weight, expected, atol=0, rtol=0)
        metadata = FileSystemReader(checkpoint_path).read_metadata().state_dict_metadata
        assert metadata["model.weight"].size == (7, 3)
        assert sorted(tuple(chunk.offsets) for chunk in metadata["model.weight"].chunks) == [(0, 0), (4, 0)]
        keys = torch.tensor([0, 6, 6, 3])
        torch.testing.assert_close(table(keys), logical[keys], atol=0, rtol=0)
        export = root / "export.safetensors"
        table.save_hf_rows(export, "engram.embed.weight")
        torch.testing.assert_close(load_file(export)["engram.embed.weight"], logical, atol=0, rtol=0)
        bad = FrozenHostEmbedding(initial.clone(), 7, group, "changed")
        with pytest.raises(ValueError, match="fingerprint"):
            checkpoint.load_model(bad, checkpoint_path)
        with pytest.raises(ValueError, match="HF fingerprint"):
            bad.load_hf_rows(export, "engram.embed.weight")
        with pytest.raises(ValueError, match="Cannot read Frozen Engram"):
            collective_check(
                lambda: table.load_hf_rows(export, "missing.weight") if rank == 0 else None
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_dcp_retains_frozen_ep_owners_in_fresh_processes(world_size, tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    source = torch.arange(21, dtype=torch.bfloat16).reshape(7, 3)
    save_file({"engram.embed.weight": source}, tmp_path / "source.safetensors")
    torch.multiprocessing.spawn(_dcp_worker, (world_size, tmp_path, False), nprocs=world_size)
    torch.multiprocessing.spawn(_dcp_worker, (world_size, tmp_path, True), nprocs=world_size)
