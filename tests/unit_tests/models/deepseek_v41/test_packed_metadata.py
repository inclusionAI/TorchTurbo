"""Validate the SP/TND data contract while the L1 Native route remains available."""

import pytest
import torch

from torchturbo.engine.config import EngineConfig
from torchturbo.models.deepseek_v41 import TurboDeepseekV41ForCausalLM
from torchturbo.models.deepseek_v41.packed_metadata import (
    PackedAttentionMetadata,
    packed_compress_kv_ids_and_positions,
)
from torchturbo.parallel import FSDPParallelPlan


def _batch(lengths):
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    count = int(cu[-1])
    ids = torch.arange(4, 4 + count).reshape(1, count)
    return {"input_ids": ids, "labels": ids.clone(), "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
            "max_length_q": max(lengths), "max_length_k": max(lengths)}


@pytest.mark.parametrize("ratio", [1, 2, 4])
def test_packed_block_positions_skip_incomplete_blocks(ratio):
    cu = torch.tensor([0, 1, 6, 8, 13], dtype=torch.int32)
    metadata = PackedAttentionMetadata.from_boundaries(cu, 16)
    positions = metadata.block_positions(ratio)
    _, expected = packed_compress_kv_ids_and_positions(metadata.segment_ids, ratio, metadata.position_ids)
    assert torch.equal(positions, expected)
    assert metadata.block_positions(ratio) is positions
    if ratio == 1:
        assert positions.data_ptr() == metadata.position_ids.data_ptr()


@pytest.mark.parametrize("offsets,width", [([0, 5, 5, 8], 8), ([0, 2147483647, -2, 1], 1)])
def test_invalid_sample_offsets_are_rejected(offsets, width):
    with pytest.raises(ValueError, match="start at zero and increase"):
        PackedAttentionMetadata.from_boundaries(torch.tensor(offsets, dtype=torch.int32), width)


def test_noncontiguous_segment_ids_cannot_override_sample_boundaries(model):
    batch = _batch([2, 2, 2])
    batch["attention_mask"] = torch.tensor([[1, 1, 2, 2, 1, 1]])
    with pytest.raises(ValueError, match="attention_mask"):
        model.on_prepare_inputs(batch)


def test_native_sp2_execution_is_still_rejected(config):
    engine = EngineConfig(parallel_plan=FSDPParallelPlan(sp_size=2))
    with pytest.raises(NotImplementedError, match="SP=1"):
        with TurboDeepseekV41ForCausalLM.init_context(config, engine):
            pytest.fail("SP2 execution must remain disabled until C06.")
