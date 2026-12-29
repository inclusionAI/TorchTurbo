"""Validate the SP/TND data contract while the L1 Native route remains available."""

import pytest
import torch

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.config import EngineConfig
from torchturbo.models.deepseek_v41 import TurboDeepseekV41ForCausalLM, packed_metadata
from torchturbo.models.deepseek_v41.attention import SequenceParallelContext
from torchturbo.models.deepseek_v41.packed_metadata import (
    PackedAttentionMetadata,
    packed_compress_kv_ids_and_positions,
    packed_compress_mask,
    prepare_metadata,
)
from torchturbo.models.modules.attention.ulysses import ulysses_pad_inputs
from torchturbo.parallel import FSDPParallelPlan
from torchturbo.runtime.cpu import CpuRuntime
from torchturbo.runtime.npu import NpuRuntime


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


def _sp_metadata(cu, local_width, rank=1, size=2):
    embeddings = torch.empty(1, local_width, 1)
    return prepare_metadata(embeddings, None, None, cu, sp_size=size, sp_rank=rank, require_boundaries=True)


def test_sp2_padding_and_cross_rank_segment(model):
    model._bind_packed_attention(sp_group=object(), sp_size=2, sp_rank=1)
    batch = _batch([5, 3, 3])
    provided = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2]])
    batch["position_ids"] = provided
    prepared = model.on_prepare_inputs(batch)
    assert prepared["position_ids"] is provided
    spec = model.get_sequence_parallel_input_slicing_spec()
    assert dict(spec.sliced_inputs) == {"inputs_embeds": 1, "position_ids": -1}
    padded = ulysses_pad_inputs(prepared, spec, 2)
    assert padded["labels"][0, -1] == -100 and "attention_mask" not in padded
    assert padded["cu_seq_lens_q"] is prepared["cu_seq_lens_q"]
    cu = padded["cu_seq_lens_q"]
    left, right = [_sp_metadata(cu, 6, rank).local_queries(6) for rank in range(2)]
    assert left.segment_ids.tolist() == [[1, 1, 1, 1, 1, 2]]
    assert right.segment_ids.tolist() == [[2, 2, 3, 3, 3, 0]]
    assert right.position_ids.tolist() == [[1, 2, 0, 1, 2, 0]]
    assert padded["labels"][:, right.token_slice].tolist() == [[10, 11, 12, 13, 14, -100]]
    assert cu.tolist() == [0, 5, 8, 11]


@pytest.mark.parametrize("rank,width", [(2, 12), (0, 11)])
def test_sp_rejects_invalid_rank_or_unaligned_mask(rank, width):
    mask = torch.ones(1, width, dtype=torch.long)
    with pytest.raises(ValueError, match="valid SP rank and an aligned"):
        prepare_metadata(torch.empty(1, 6, 1), mask, None, None, sp_size=2, sp_rank=rank, require_boundaries=True)


@pytest.mark.parametrize("runtime", [CpuRuntime, NpuRuntime])
@pytest.mark.parametrize("lengths", [[8, 3], [2, 2, 4, 3]])
def test_sp_engram_keeps_local_context_across_shards(config, monkeypatch, npu_dispatcher, runtime, lengths):
    npu_dispatcher({})
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    config.text_config.engram_max_ngram_size = 4
    monkeypatch.setattr("torchturbo.models.deepseek_v41.model.get_device_runtime", runtime)
    config.text_config.engram_layer_ids = [2, 1]
    config.text_config.engram_num_embeddings = [64, 128]
    model = TurboDeepseekV41ForCausalLM(config)
    spec = model.get_sequence_parallel_input_slicing_spec()
    batch = ulysses_pad_inputs(model.on_prepare_inputs(_batch(lengths)), spec, 2)
    ids, cu = batch["input_ids"], batch["cu_seq_lens_q"]
    segments = PackedAttentionMetadata.from_boundaries(cu, ids.size(1)).segment_ids
    expected = model.engram_hash(ids, segments)[:, 6:]
    local_embeddings = model.embed(ids[:, 6:])
    widths = []
    model.engram_hash.register_forward_pre_hook(lambda _, args: widths.append(args[0].size(1)))
    model._bind_packed_attention(sp_group=object(), sp_size=2, sp_rank=0)
    model._bind_packed_attention(sp_group=object(), sp_size=2, sp_rank=1)
    embeddings = model.embed(ids)
    metadata, _, inputs = model._decoder_inputs(embeddings, ids, None, None, cu)
    torch.testing.assert_close(embeddings, local_embeddings)
    for layer_id in config.text_config.engram_layer_ids:
        layer = model.layers[layer_id]
        index = layer.engram_hash_index
        hashes = expected[:, :, index]
        if runtime is NpuRuntime:
            torch.testing.assert_close(inputs[index].memory, layer.engram.embed(hashes).flatten(-2))
        else:
            torch.testing.assert_close(inputs[index], hashes)
    assert widths == [6 + 3]  # Local tokens plus three left neighbors for the first 4-gram.

    gathered = []

    def gather(context, rows):
        gathered.append(context.rank)
        return torch.cat((rows, rows), dim=1)

    monkeypatch.setattr(SequenceParallelContext, "gather", gather)
    model.layers[1].attn.compressor(embeddings, metadata)
    assert gathered == [1]
    model._bind_packed_attention(sp_group=None, sp_size=1, sp_rank=0)
    assert model.embed(ids).size(1) == ids.size(1)


def test_layouts_share_one_host_boundary_read(monkeypatch):
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    metadata = PackedAttentionMetadata.from_boundaries(cu, 4)
    indices = torch.tensor([[[-1], [0], [-1], [1]]])
    reads = []
    tolist = torch.Tensor.tolist

    def record(tensor):
        if tensor is cu:
            reads.append(tensor)
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", record)
    metadata.indexer_layout(4, 2)
    metadata.sparse_layout(4, 2, indices)
    selection = metadata.validate_selection(4, indices, 2)
    assert selection.bounds is metadata.layout_source.block_bounds(2)
    assert selection.counts_by_row is None
    assert len(reads) == 1


def test_new_topk_reuses_boundaries_without_reusing_slots():
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 1, 7], dtype=torch.int32), 8)
    slots = torch.tensor([[[-1], [-1], [0], [0], [1], [0], [2], [-1]]], dtype=torch.int32)
    empty, = metadata.sparse_layout(8, 2, slots[..., :0]).groups
    assert not empty.blocks and empty.indices is None
    window, first = metadata.sparse_layout(8, 2, slots).groups
    slots[0, 4] = -1
    assert len(metadata.sparse_layout(8, 2, slots).groups) > 2
    slots[0, 4] = 0
    new_window, second = metadata.sparse_layout(8, 2, slots).groups
    assert new_window.query_cu is window.query_cu and new_window.indices is None
    assert first.query_cu is second.query_cu and first.original_cu is second.original_cu
    assert first.compressed_cu is second.compressed_cu and first.residuals is second.residuals
    assert first.indices[:, 0, 0].tolist() == [-1, 0, 0, 1, 0, 2]
    assert second.indices[:, 0, 0].tolist() == [-1, 0, 0, 0, 0, 2]


def test_mla_batches_sample_local_slots_without_reordering_kl(monkeypatch):
    metadata = PackedAttentionMetadata.from_boundaries(torch.arange(0, 17, 4, dtype=torch.int32), 16)
    slots = torch.tensor([[[-1, -1], [-1, 0], [0, -1], [1, 0]]]).repeat(1, 4, 1)
    offsets = torch.arange(0, 8, 2).repeat_interleave(4)[:, None]
    slots = torch.where(slots < 0, -1, slots + offsets)
    original = slots.clone()
    monkeypatch.setattr(packed_metadata, "_SORT_ELEMENTS", 14)
    monkeypatch.setattr(torch, "cat", lambda *args: pytest.fail("Regular MLA slots must share storage."))
    sizes = []
    sort = torch.sort

    def record(values, **kwargs):
        sizes.append(values.size(0))
        return sort(values, **kwargs)

    monkeypatch.setattr(torch, "sort", record)
    group, = metadata.sparse_layout(16, 2, slots).groups
    assert sizes == [7, 7, 2]
    assert group.indices[:, 0].tolist() == [[-1, -1], [0, -1], [0, -1], [0, 1]] * 4
    torch.testing.assert_close(slots, original)


def test_sp2_shifted_targets_keep_valid_cross_rank_tokens(model, monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    model._bind_packed_attention(sp_group=object(), sp_size=2, sp_rank=1)
    prepared = model.on_prepare_inputs(_batch([5, 3, 3]))
    padded = ulysses_pad_inputs(prepared, model.get_sequence_parallel_input_slicing_spec(), 2)
    assert padded["position_ids"].tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2, 0]]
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
    meta = _sp_metadata(torch.tensor([0, 5, 8, 11], dtype=torch.int32), 6)
    ids, positions = packed_compress_kv_ids_and_positions(meta.segment_ids, 2, meta.position_ids)
    assert meta.block_bounds(2) == [0, 2, 3, 4]
    assert ids.tolist() == [[1, 1, 2, 3]]
    assert positions.tolist() == [[0, 2, 0, 0]]
    right = meta.local_queries(6)
    invisible = packed_compress_mask(right.segment_ids, ids.unsqueeze(1), positions.unsqueeze(1), 2,
                                     right.position_ids)
    assert (~invisible[0]).nonzero().tolist() == [[0, 2], [1, 2], [3, 3], [4, 3]]
    short_ids, short_positions = packed_compress_kv_ids_and_positions(meta.segment_ids, 4, meta.position_ids)
    assert meta.block_bounds(4) == [0, 1, 1, 1]
    assert short_ids.tolist() == [[1]] and short_positions.tolist() == [[0]]


def test_aligned_inputs_and_padding_only_rank(model):
    prepared = model.on_prepare_inputs(_batch([4, 4]))
    padded = ulysses_pad_inputs(prepared, model.get_sequence_parallel_input_slicing_spec(), 2)
    assert padded["input_ids"] is prepared["input_ids"]
    meta = _sp_metadata(torch.tensor([0, 1], dtype=torch.int32), 2, rank=3, size=4)
    empty = meta.local_queries(2)
    assert empty.segment_ids.tolist() == empty.position_ids.tolist() == [[0, 0]]
    ids, positions = packed_compress_kv_ids_and_positions(meta.segment_ids, 2, meta.position_ids)
    assert meta.block_bounds(2) == [0, 0] and ids.numel() == positions.numel() == 0
    meta.check_compressed_indices(empty, torch.full((1, 2, 1), -1), 2)


@pytest.mark.parametrize("offsets,width", [([0, 5, 5, 8], 8), ([0, 2147483647, -2, 1], 1)])
def test_invalid_sample_offsets_are_rejected(offsets, width):
    with pytest.raises(ValueError, match="start at zero and increase"):
        PackedAttentionMetadata.from_boundaries(torch.tensor(offsets, dtype=torch.int32), width)


def test_valid_compressed_indices_include_global_blocks_and_unused_slots():
    meta = _sp_metadata(torch.tensor([0, 5, 8, 11], dtype=torch.int32), 6)
    indices = torch.tensor([[[2, -1], [2, -1], [-1, -1], [3, -1], [3, -1], [-1, -1]]], dtype=torch.int32)
    meta.check_compressed_indices(meta.local_queries(6), indices, 2)


@pytest.mark.parametrize(
    "query,block,error",
    [(0, 4, "in range"), (0, 2**32 + 2, "in range"), (0, -2, "in range"),
     (0, 1, "cross-sample"), (2, 3, "noncausal"), (5, 3, "padded")],
)
def test_invalid_compressed_indices_are_rejected(query, block, error):
    meta = _sp_metadata(torch.tensor([0, 5, 8, 11], dtype=torch.int32), 6)
    indices = torch.full((1, 6, 1), -1, dtype=torch.int64)
    indices[0, query, 0] = block
    with pytest.raises(ValueError, match=error):
        meta.check_compressed_indices(meta.local_queries(6), indices, 2)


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


@pytest.mark.parametrize("rank,valid", [(0, 2), (2, 1), (3, 0)])
def test_sp_router_excludes_padding_from_expert_counts(model, monkeypatch, planned_moe, rank, valid):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 4 if group == "sp" else 1)
    batch = model.on_prepare_inputs(_batch([5]))
    padded = ulysses_pad_inputs(batch, model.get_sequence_parallel_input_slicing_spec(), 4)
    context = {"sp": {"sp_group": "sp", "sp_size": 4, "sp_rank": rank}}
    runtime = model.get_moe_runtime_inputs(padded, context)
    layer = planned_moe(model.layers[0].ffn, sp_group=context["sp"]["sp_group"])
    assert layer.router.sp_group is context["sp"]["sp_group"]
    logits = torch.zeros(2, model.config.text_config.n_routed_experts)
    _, routes, _ = layer.router.routing(logits, padding_mask=runtime.padding_mask)
    torch.testing.assert_close(layer.router.local_tokens_per_expert, routes[:valid].sum(dim=0).float())
