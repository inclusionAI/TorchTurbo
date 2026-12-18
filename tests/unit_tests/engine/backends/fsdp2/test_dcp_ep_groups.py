"""Exercise shared optimizer group metadata with rank-local expert state."""

from pathlib import Path
import sys

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from torchturbo.engine.backends.fsdp2.checkpoint.dcp import DcpCheckpoint
from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.models.modules.moe.moe_config import MoEConfig


def _build_model_and_optimizer(edp_mesh, rank: int, *, resume: bool):
    model = nn.Module()
    model.shared = nn.Parameter(torch.full((2,), 1.5))
    model.experts = GroupedMLP(2, False, MoEConfig(hidden_size=4, moe_ffn_hidden_size=3))
    for index, layer in enumerate((model.experts.fc1_linear, model.experts.fc2_linear)):
        value = torch.full(layer.weight.shape, 1.0 + rank + index)
        distributed = DTensor.from_local(value, edp_mesh, (Shard(0),))
        layer.weight = nn.Parameter(distributed)
    optimizer = torch.optim.AdamW([
        {
            "params": list(model.experts.parameters()),
            "lr": 0.003 if not resume else 0.02,
            "betas": (0.8, 0.91),
            "weight_decay": 0.07,
        },
        {
            "params": [model.shared],
            "lr": 0.002 if not resume else 0.01,
            "betas": (0.7, 0.98),
            "weight_decay": 0.0,
        },
    ])
    return model, optimizer


def _step(model, optimizer, rank: int, step: int, *, use_second_expert: bool) -> None:
    model.shared.grad = torch.full_like(model.shared, 0.2 * step)
    first = model.experts.fc1_linear.weight
    first.grad = torch.full_like(first, 0.11 * (rank + step))
    if use_second_expert:
        second = model.experts.fc2_linear.weight
        second.grad = torch.full_like(second, 0.17 * (rank + step))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _worker(rank: int, root: Path) -> None:
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2)
    try:
        edp_mesh = DeviceMesh("cpu", torch.arange(2).reshape(1, 2), mesh_dim_names=("edp", "ep"))["edp"]
        reference, optimizer = _build_model_and_optimizer(edp_mesh, rank, resume=False)
        _step(reference, optimizer, rank, 1, use_second_expert=False)
        assert reference.experts.fc2_linear.weight not in optimizer.state

        checkpoint = DcpCheckpoint(ep_rank=rank, ep_size=2, edp_mesh=edp_mesh)
        model_dir = str(root / "model")
        optimizer_dir = str(root / "optimizer")
        checkpoint.save_model(reference, model_dir)
        checkpoint.save_optimizer(optimizer, reference, optimizer_dir)

        saved = {"optimizer": {"param_groups": [{"params": []}, {"params": []}]}}
        dcp.load(saved, checkpoint_id=optimizer_dir)
        assert saved["optimizer"]["param_groups"] == [
            {"params": ["experts.weight1", "experts.weight2"]},
            {"params": ["shared"]},
        ]
        metadata = dcp.FileSystemReader(optimizer_dir).read_metadata()
        saved_fqns = {
            path[2] for path in metadata.planner_data.values()
            if len(path) >= 3 and path[:2] == ("optimizer", "state")
        }
        assert saved_fqns == {"shared", "experts.weight1::ep0", "experts.weight1::ep1"}

        resumed, resumed_optimizer = _build_model_and_optimizer(edp_mesh, rank, resume=True)
        checkpoint.load_model(resumed, model_dir)
        checkpoint.load_optimizer(resumed_optimizer, resumed, optimizer_dir)
        expected = get_optimizer_state_dict(reference, optimizer)
        actual = get_optimizer_state_dict(resumed, resumed_optimizer)
        assert actual["param_groups"] == expected["param_groups"]
        assert resumed.experts.fc2_linear.weight not in resumed_optimizer.state
        torch.testing.assert_close(actual["state"], expected["state"], rtol=0, atol=0)

        _step(reference, optimizer, rank, 2, use_second_expert=True)
        _step(resumed, resumed_optimizer, rank, 2, use_second_expert=True)
        torch.testing.assert_close(resumed.state_dict(), reference.state_dict(), rtol=0, atol=0)
        updated = get_optimizer_state_dict(resumed, resumed_optimizer)
        expected_updated = get_optimizer_state_dict(reference, optimizer)
        assert updated["param_groups"] == expected_updated["param_groups"]
        torch.testing.assert_close(updated["state"], expected_updated["state"], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires the Gloo backend")
def test_ep_optimizer_group_options_and_local_expert_state(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_worker, (tmp_path,), nprocs=2)
