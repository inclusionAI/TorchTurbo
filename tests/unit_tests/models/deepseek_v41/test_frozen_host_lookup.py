"""Verify node-local storage and rank-independent frozen Engram lookups."""

from datetime import timedelta
import sys

import pytest
import torch
import torch.distributed as dist

from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM
from torchturbo.models.modules.cpu_resident import NodeSharedCPUResidentParameter


def make_host_table(config: DeepseekV41Config, rows: int, dim: int, device: str = "meta") -> torch.nn.Embedding:
    text = config.text_config
    text.engram_host_offload = True
    text.engram_num_embeddings = [rows]
    text.engram_head_dim = dim
    with torch.device(device):
        model = TurboDeepseekV41ForCausalLM(config)
    table = model.layers[text.engram_layer_ids[0]].engram.embed
    assert isinstance(table, torch.nn.Embedding)
    assert isinstance(table.weight, NodeSharedCPUResidentParameter)
    return table


def _worker(rank, root, world_size, config):
    dist.init_process_group(
        "gloo", init_method=(root / "pg").as_uri(), rank=rank, world_size=world_size,
        timeout=timedelta(seconds=40),
    )
    try:
        table = make_host_table(config, 7, 3)
        assert table.weight.is_meta and table.weight.dtype == torch.bfloat16
        table.weight.directory = root
        table.weight.materialize_()
        logical = torch.arange(21, dtype=torch.bfloat16).reshape(7, 3) + 32 * (rank // 2)
        # Only the first rank on each simulated node writes the shared mapping.
        if rank % 2 == 0:
            table.weight.copy_(logical)
        dist.barrier()
        torch.testing.assert_close(table.weight, logical, rtol=0, atol=0)
        if rank % 2:
            for invalid in (-1, 7):
                with pytest.raises(IndexError):
                    table(torch.tensor([invalid]))
        else:
            assert table(torch.empty(1, 0, dtype=torch.long)).shape == (1, 0, 3)
        requested = torch.tensor([[6, 0], [6, 3]]).T
        got = table(requested)
        torch.testing.assert_close(got, logical[requested], rtol=0, atol=0)
        assert not got.requires_grad
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_frozen_table_shared_only_within_node(world_size, monkeypatch, tmp_path, config):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    torch.multiprocessing.spawn(_worker, (tmp_path, world_size, config), nprocs=world_size)


def test_frozen_lookup_without_collectives(config):
    weight = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)
    rows = torch.tensor([3, 0, 3], dtype=torch.long)
    table = make_host_table(config, 4, 2, device="cpu")
    table.weight.copy_(weight)
    torch.testing.assert_close(table(rows), weight[rows], rtol=0, atol=0)
