"""Validate the SP/TND data contract while the L1 Native route remains available."""

import pytest
import torch

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.config import EngineConfig
from torchturbo.models.deepseek_v41 import TurboDeepseekV41ForCausalLM
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.models.deepseek_v41.packed_metadata import packed_compress_mask
from torchturbo.models.modules.attention.ulysses import ulysses_pad_inputs
from torchturbo.parallel import FSDPParallelPlan


def _batch(lengths):
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    count = int(cu[-1])
    ids = torch.arange(4, 4 + count).reshape(1, count)
    return {"input_ids": ids, "labels": ids.clone(), "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
            "max_length_q": max(lengths), "max_length_k": max(lengths)}


def test_sp2_padding_and_cross_rank_segment(model):
    batch = _batch([5, 3, 3])
    provided = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2]])
    batch["position_ids"] = provided
    prepared = model.on_prepare_inputs(batch)
    assert prepared["position_ids"] is provided
    spec = model.get_sequence_parallel_input_slicing_spec()
    assert dict(spec.sliced_inputs) == {"input_ids": 1, "inputs_embeds": 1, "position_ids": -1}
    padded = ulysses_pad_inputs(prepared, spec, 2)
    assert padded["labels"][0, -1] == -100 and padded["attention_mask"][0, -1] == 0
    assert padded["cu_seq_lens_q"] is prepared["cu_seq_lens_q"]
    meta = PackedAttentionMetadata.from_boundaries(padded["cu_seq_lens_q"], padded["input_ids"].size(1))
    with pytest.raises(ValueError, match="aligned"):
        PackedAttentionMetadata.from_boundaries(prepared["cu_seq_lens_q"], 11).query_shard(2, 0)
    left, right = [meta.query_shard(2, rank) for rank in range(2)]
    assert left.segment_ids.tolist() == [[1, 1, 1, 1, 1, 2]]
    assert right.segment_ids.tolist() == [[2, 2, 3, 3, 3, 0]]
    assert right.position_ids.tolist() == [[1, 2, 0, 1, 2, 0]]
    assert padded["labels"][:, right.token_slice].tolist() == [[10, 11, 12, 13, 14, -100]]
    assert meta.cu_seqlens.tolist() == [0, 5, 8, 11]


def test_sp2_shifted_targets_keep_valid_cross_rank_tokens(model, monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    prepared = model.on_prepare_inputs(_batch([5, 3, 3]))
    padded = ulysses_pad_inputs(prepared, model.get_sequence_parallel_input_slicing_spec(), 2)
    expected = [[5, 6, 7, 8, -100, 10], [11, -100, 13, 14, -100, -100]]
    count = 0
    for rank, targets in enumerate(expected):
        shifted, normalizers, _ = FSDP2Backend._prepare_loss_labels(
            [torch.empty(1, 6, 1)],
            padded["labels"],
            sp_size=2,
            sp_group=None,
            sp_rank=rank,
            num_items_in_batch=None,
            cu_seq_lens=padded["cu_seq_lens_q"],
        )
        assert shifted[0].tolist() == [targets]
        assert normalizers[0].item() == 8 * 2
        count += shifted[0].ne(-100).sum().item()
    assert count == 8


def test_compressed_kv_is_global_causal_and_drops_partial_blocks():
    meta = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 5, 8, 11], dtype=torch.int32), 12)
    cu, ids, positions = meta.compressed_kv(2)
    assert cu.tolist() == [0, 2, 3, 4]
    assert ids.tolist() == [[1, 1, 2, 3]]
    assert positions.tolist() == [[0, 2, 0, 0]]
    right = meta.query_shard(2, 1)
    invisible = packed_compress_mask(right.segment_ids, ids.unsqueeze(1), positions.unsqueeze(1), 2,
                                     right.position_ids)
    assert (~invisible[0]).nonzero().tolist() == [[0, 2], [1, 2], [3, 3], [4, 3]]
    short_cu, short_ids, short_positions = meta.compressed_kv(4)
    assert short_cu.tolist() == [0, 1, 1, 1]
    assert short_ids.tolist() == [[1]] and short_positions.tolist() == [[0]]


def test_aligned_inputs_and_padding_only_rank(model):
    prepared = model.on_prepare_inputs(_batch([4, 4]))
    padded = ulysses_pad_inputs(prepared, model.get_sequence_parallel_input_slicing_spec(), 2)
    assert padded["input_ids"] is prepared["input_ids"]
    meta = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 1], dtype=torch.int32), 8)
    empty = meta.query_shard(4, 3)
    assert empty.segment_ids.tolist() == empty.position_ids.tolist() == [[0, 0]]
    cu, ids, positions = meta.compressed_kv(2)
    assert cu.tolist() == [0, 0] and ids.numel() == positions.numel() == 0
    meta.check_compressed_indices(empty, torch.full((1, 2, 1), -1), 2)


@pytest.mark.parametrize("offsets,width", [([0, 5, 5, 8], 8), ([0, 2147483647, -2, 1], 1)])
def test_invalid_sample_offsets_are_rejected(offsets, width):
    with pytest.raises(ValueError, match="must increase"):
        PackedAttentionMetadata.from_boundaries(torch.tensor(offsets, dtype=torch.int32), width)


def test_valid_compressed_indices_include_global_blocks_and_unused_slots():
    meta = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 5, 8, 11], dtype=torch.int32), 12)
    indices = torch.tensor([[[2, -1], [2, -1], [-1, -1], [3, -1], [3, -1], [-1, -1]]], dtype=torch.int32)
    meta.check_compressed_indices(meta.query_shard(2, 1), indices, 2)


@pytest.mark.parametrize(
    "query,block,error",
    [(0, 4, "in range"), (0, -2, "in range"), (0, 1, "cross-sample"),
     (2, 3, "noncausal"), (5, 3, "padded")],
)
def test_invalid_compressed_indices_are_rejected(query, block, error):
    meta = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 5, 8, 11], dtype=torch.int32), 12)
    indices = torch.full((1, 6, 1), -1, dtype=torch.int64)
    indices[0, query, 0] = block
    with pytest.raises(ValueError, match=error):
        meta.check_compressed_indices(meta.query_shard(2, 1), indices, 2)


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
