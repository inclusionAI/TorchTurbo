"""Engine SP LM-loss path: local shards sum to the full-sequence mean CE."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime.cpu import CpuRuntime

# Two packed samples whose shared boundary (3) sits inside rank 0's shard for
# sp_size=2, and exactly on the shard boundary for sp_size=4 at position 8.
INPUT_IDS = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]])
CU_SEQ_LENS = torch.tensor([0, 3, 16], dtype=torch.int32)


def _stub_backend() -> FSDP2Backend:
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.config = SimpleNamespace(
        loss_chunk=SimpleNamespace(enabled=False, chunk_size=1024),
        mtp=SimpleNamespace(enabled=False, loss_scaling_factor=0.0),
    )
    return backend


def _shifted_labels(labels: torch.Tensor, cu_seq_lens: torch.Tensor) -> torch.Tensor:
    """Reference for ``_prepare_loss_labels``' shift + segment-boundary mask."""
    positions = torch.arange(labels.size(-1))
    segment_index = torch.bucketize(positions, cu_seq_lens[1:], right=True).clamp(
        max=cu_seq_lens.numel() - 2
    )
    sequence_ends = cu_seq_lens[segment_index + 1]
    shifted = F.pad(labels[:, 1:], (0, 1), value=-100)
    return shifted.masked_fill(positions + 1 >= sequence_ends, -100)


def _reference_loss(logits: torch.Tensor, labels: torch.Tensor, cu_seq_lens) -> float:
    shifted = _shifted_labels(labels, cu_seq_lens)
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), shifted.reshape(-1), reduction="mean"
    ).item()


def _worker(rank: int, init_file: str, sp_size: int) -> None:
    get_or_create_ops(device_runtime=CpuRuntime())
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=sp_size
    )
    try:
        torch.manual_seed(0)
        full_logits = torch.randn(1, INPUT_IDS.size(1), 32)
        reference = _reference_loss(full_logits, INPUT_IDS, CU_SEQ_LENS)

        local_length = INPUT_IDS.size(1) // sp_size
        local_logits = full_logits[:, rank * local_length : (rank + 1) * local_length]
        outputs = SimpleNamespace(logits=local_logits.contiguous(), mtp_logits=None)

        total, components = FSDP2Backend._compute_lm_loss_with_sp(
            _stub_backend(),
            model=None,
            outputs=outputs,
            labels=INPUT_IDS,
            chunk_hidden_states=None,
            sp_size=sp_size,
            sp_group=dist.group.WORLD,
            sp_rank=rank,
            num_items_in_batch=None,
            mtp_loss_scaling_factor=0.0,
            cu_seq_lens=CU_SEQ_LENS,
            loss_scale=None,
        )

        # Adapters apply this SP factor before backward; the raw engine loss is
        # the full-sequence mean divided by sp_size.
        sp_loss = total.item() * sp_size
        assert abs(sp_loss - reference) <= 1e-5 * abs(reference), (
            sp_size,
            rank,
            sp_loss,
            reference,
        )
        assert len(components) == 1
        assert abs(components[0].item() * sp_size - reference) <= 1e-5 * abs(reference)
    finally:
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.parametrize("sp_size", [2, 4])
def test_sp_loss_matches_full_sequence_mean(tmp_path, sp_size):
    mp.spawn(
        _worker,
        args=(str(tmp_path / f"sp-loss-{sp_size}"), sp_size),
        nprocs=sp_size,
        join=True,
    )
