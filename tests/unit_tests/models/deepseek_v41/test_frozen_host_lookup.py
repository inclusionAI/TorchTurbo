"""Verify actual EP exchanges between CPU owner shards."""

from datetime import timedelta
import sys

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from torchturbo.models.deepseek_v41.engram.host_embedding import lookup_frozen_rows


def _worker(rank, root, world_size):
    dist.init_process_group(
        "gloo", init_method=(root / "pg").as_uri(), rank=rank, world_size=world_size,
        timeout=timedelta(seconds=40),
    )
    try:
        mesh = init_device_mesh("cpu", (world_size // 2, 2), mesh_dim_names=("edp", "ep"))
        group = mesh["ep"].get_group()
        owner = dist.get_rank(group)
        logical = torch.arange(21, dtype=torch.bfloat16).reshape(7, 3)
        padded = torch.nn.functional.pad(logical, (0, 0, 0, 1))
        weight = padded[owner * 4:(owner + 1) * 4].clone()
        requested = torch.tensor([[6, 0, 6, 3]], dtype=torch.long) if owner == 0 else torch.empty(1, 0, dtype=torch.long)
        got = lookup_frozen_rows(weight, requested, 7, group)
        torch.testing.assert_close(got, logical[requested], rtol=0, atol=0)
        assert not got.requires_grad
        invalid = torch.tensor([7]) if owner == 1 else torch.tensor([1])
        with pytest.raises(IndexError, match="Engram row IDs"):
            lookup_frozen_rows(weight, invalid, 7, group)
        repaired = lookup_frozen_rows(weight, torch.tensor([6, 1]), 7, group)
        torch.testing.assert_close(repaired, logical[[6, 1]], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_frozen_table_routes_to_owners_with_empty_and_invalid_requests(world_size, monkeypatch, tmp_path):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_worker, (tmp_path, world_size), nprocs=world_size)


def test_ep1_reads_cpu_storage_without_collectives():
    weight = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)
    rows = torch.tensor([3, 0, 3], dtype=torch.long)
    torch.testing.assert_close(lookup_frozen_rows(weight, rows, 4, None), weight[rows], rtol=0, atol=0)
