"""Verify the shared-slot contract at a SWA boundary."""

from types import SimpleNamespace

import pytest
import torch

from torchturbo.models.deepseek_v41 import TurboDeepseekV41ForCausalLM
from torchturbo.models.deepseek_v41 import attention as sparse_attention
from torchturbo.models.deepseek_v41.attention import (
    SequenceParallelContext,
    packed_sparse_attention,
)
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41Attention,
    DeepseekV41DecoderLayer,
    DeepseekV41RotaryEmbedding,
    SharedAttentionState,
    get_window_topk_idxs,
)
from torchturbo.models.deepseek_v41.packed_metadata import (
    metadata_from_segments,
    prepare_metadata,
)


@pytest.mark.parametrize("leading", [0, 1])
def test_contiguous_indexer_rows_only_pad_missing_queries(monkeypatch, leading):
    segments = [1] * leading + [2, 2, 3, 3, 0]
    metadata = metadata_from_segments(torch.tensor([segments]))
    indexer = SimpleNamespace(compress_ratio=2, index_topk=1, candidate_block_size=8, is_candidate_source=False)
    slots = torch.zeros(4, 1, 1, dtype=torch.int32)
    monkeypatch.setattr(sparse_attention, "ops", SimpleNamespace(lightning_indexer_v2=lambda *a, **kw: (slots, None)))
    monkeypatch.setattr(torch.Tensor, "index_copy_", lambda *a: pytest.fail("Contiguous queries need no scatter"))
    q = torch.ones(1, len(segments), 1, 2)
    result, _ = sparse_attention.select_indexer_blocks(indexer, q, q[..., 0], torch.ones(1, 2, 2), None, metadata)
    assert result.flatten().tolist() == [-1] * leading + [-1, 0, -1, 1, -1]

    with monkeypatch.context() as mp:
        mp.setattr(type(metadata), "check_compressed_indices", lambda *a: pytest.fail("Repeated TopK scan"))
        metadata.sparse_layout(q.size(1), 2, result)
        assert metadata.validate_selection(q.size(1), result, 2).counts_by_row is None
    result[0, -1, 0] = 0
    with pytest.raises(ValueError, match="padded"):
        metadata.sparse_layout(q.size(1), 2, result)


@pytest.mark.parametrize("width", [2, 6])
@pytest.mark.parametrize("packed", [False, True])
def test_window_exchange_matches_global_kv_and_gradients(model, monkeypatch, npu_dispatcher, width, packed):
    window = model.config.text_config.sliding_window
    size = 4
    length = size * width
    cu = torch.tensor([0, width + 1, 3 * width] if packed else [0, length], dtype=torch.int32)
    kv = torch.randn(1, length, 2, requires_grad=True)
    tails = [chunk[:, -(window - 1):] for chunk in kv.chunk(size, dim=1)]
    gathered = []

    def gather(context, rows):
        torch.testing.assert_close(rows, tails[context.rank])
        output = torch.cat(tails, dim=1)
        gathered.append(output)
        return output

    def swa(q, original, *_args, cu_seq_lens_q, cu_seq_lens_ori_kv, **_kwargs):
        q_lengths = cu_seq_lens_q.diff().tolist()
        kv_lengths = cu_seq_lens_ori_kv.diff().tolist()
        results = []
        for length, sample in zip(q_lengths, original.split(kv_lengths), strict=True):
            # The kernel aligns each query run with the right end of its own sample.
            for end in range(len(sample) - length + 1, len(sample) + 1):
                results.append(sample[max(0, end - window):end].sum(0))
        return torch.stack(results)

    monkeypatch.setattr(SequenceParallelContext, "gather", gather)
    npu_dispatcher({"sparse_flash_mla": swa})
    outputs, reference = [], []
    for rank, chunk in enumerate(kv.chunk(size, dim=1)):
        model._bind_packed_attention(sp_group=object(), sp_size=size, sp_rank=rank)
        start = rank * width
        metadata = model._prepare_metadata(chunk, None, None, cu)
        attn = model.layers[0].attn
        actual, _ = attn.pre_attention_ops._window_kv(chunk, metadata)
        slots = get_window_topk_idxs(window, 1, length, kv.device, metadata.segment_ids,
                                     query_start=start, query_end=start + width)
        rows = slots[slots >= 0]
        assert actual.size(1) == rows.unique().numel()
        outputs.append(attn.inner_attention_ops(
            chunk.unsqueeze(2), actual, None, None, None, torch.zeros(1), metadata=metadata,
        ).squeeze(2))
        visible = kv[0, slots.clamp_min(0)].masked_fill(slots[..., None] < 0, 0)
        reference.append(visible.sum(-2))

    out, expected = torch.cat(outputs), torch.cat(reference)
    torch.testing.assert_close(out, expected)
    # Even rank 0 and the padding-only rank must keep the collective in backward.
    grad, *_ = torch.autograd.grad(out.sum(), (kv, *gathered))
    torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), kv)[0])


@pytest.mark.parametrize("ratio, bounds, visible", [
    (1, [0, 4, 11, 12, 16], slice(4, 16)),
    (2, [0, 4, 11, 12, 16], slice(2, 7)),
    (2, [0, 8, 9, 10, 11, 12, 13, 14, 15, 16], slice(0, 0)),
])
def test_shared_keys_retain_only_visible_storage(config, monkeypatch, npu_dispatcher, ratio, bounds, visible):
    npu_dispatcher({})
    config.text_config.compress_ratios = [0, ratio, ratio]
    model = TurboDeepseekV41ForCausalLM(config)
    model._bind_packed_attention(sp_group=object(), sp_size=2, sp_rank=1)
    monkeypatch.setattr(SequenceParallelContext, "gather", lambda self, x: torch.cat((x, x), dim=1))
    layer = model.layers[1]
    layer.attn.indexer.wk.weight.requires_grad_(True)
    x = torch.randn(1, 8, config.text_config.hidden_size, requires_grad=True)
    metadata = model._prepare_metadata(x, None, None, torch.tensor(bounds, dtype=torch.int32))
    # Build SWA first. Trimming its halo must not move the first compressed block.
    metadata.sparse_layout(8, 0, None, config.text_config.sliding_window - 1)
    rotary = model.rotary_emb(metadata.position_ids[:, 8:])
    args = (x, SharedAttentionState(), metadata, rotary.yarn_inv_freq)
    full = DeepseekV41DecoderLayer._compute_shared_kv(layer, *args)
    compact = layer._compute_shared_kv(*args)
    expected = tuple(k[:, visible] for k in full[:2])
    for actual, ref in zip(compact[:2], expected, strict=True):
        torch.testing.assert_close(actual, ref)
        assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()

    params = (x, layer.attn.compressor.wkv.weight, layer.attn.indexer.wk.weight)
    dy = tuple(torch.randn_like(k) for k in expected)
    torch.testing.assert_close(torch.autograd.grad(compact[:2], params, dy),
                               torch.autograd.grad(expected, params, dy))


def test_window_attention_does_not_consume_preceding_csa_slots(config):
    config.text_config.compress_ratios = [0, 2, 0]
    config.text_config.index_source_layer_ids = [1]
    attn = DeepseekV41Attention(config.text_config, 2)
    attn.init_weights(0.02)
    hidden_states = torch.randn(1, 5, config.text_config.hidden_size)
    metadata = metadata_from_segments(torch.ones(1, 5, dtype=torch.long))
    compressed = torch.randn(1, 2, config.text_config.head_dim, requires_grad=True)
    indices = torch.tensor([[[-1, -1], [0, -1], [0, -1], [0, 1], [0, 1]]])
    plain = DeepseekV41RotaryEmbedding(config.text_config)(metadata.position_ids).plain
    output = attn(hidden_states, compressed, None, indices, None, metadata, plain)
    reference = attn(hidden_states, None, None, None, None, metadata, plain)
    torch.testing.assert_close(output.hidden_states, reference.hidden_states, atol=0, rtol=0)
    assert output.selection is None
    assert torch.autograd.grad(output.hidden_states.sum(), compressed, allow_unused=True)[0] is None


@pytest.mark.parametrize("mask", [[[0, 1, 1]], [[1, 0, 2]], [[1, 1], [2, 2]]])
def test_fused_attention_requires_one_right_padded_row(mask):
    with pytest.raises(ValueError, match="Fused attention"):
        metadata_from_segments(torch.tensor(mask))


def test_global_padding_placeholder_keeps_zero_gradient_edges():
    width = 8
    geometry = metadata_from_segments(torch.zeros(1, width, dtype=torch.long))
    q = torch.randn(1, width, 2, 512, requires_grad=True)
    kv = torch.randn(1, width, 512, requires_grad=True)
    compressed = torch.empty(1, 0, 512, requires_grad=True)
    sinks = torch.randn(2, requires_grad=True)
    output = packed_sparse_attention(q, kv, compressed, None, sinks, 512 ** -0.5, 2, geometry, window_size=128)
    assert torch.count_nonzero(output) == 0
    for gradient in torch.autograd.grad(output.sum(), (q, kv, compressed, sinks)):
        assert torch.count_nonzero(gradient) == 0


def test_window_only_shard_keeps_unused_compressed_gradient(npu_dispatcher):
    metadata = metadata_from_segments(torch.tensor([[1, 2, 3, 3]]))
    npu_dispatcher({"sparse_flash_mla": lambda q, *args, **kwargs: q})
    q = torch.randn(1, 2, 1, 2)
    compressed = torch.randn(1, 1, 2, requires_grad=True)
    slots = torch.full((1, 2, 1), -1, dtype=torch.int32)
    output = packed_sparse_attention(
        q, torch.randn(1, 4, 2), compressed, slots, torch.zeros(1), 1.0, 2, metadata, window_size=128,
    )
    torch.testing.assert_close(output, q)
    assert torch.count_nonzero(torch.autograd.grad(output.sum(), compressed)[0]) == 0


@pytest.mark.parametrize("compact", [False, True])
def test_interleaved_groups_restore_local_order_and_zero_padding(npu_dispatcher, compact):
    def mla(q, kv, blocks, indices, *args, **kwargs):
        if blocks is not None:
            torch.testing.assert_close(blocks[:, 0], compressed[0, 3:])
            assert indices.flatten().tolist() == [-1, 0, -1, 0]
        return q * (2 if blocks is not None else 3)

    npu_dispatcher({"sparse_flash_mla": mla})
    # The second rank skips three global blocks and has a window-only token between samples.
    q = torch.randn(1, 6, 1, 2, requires_grad=True)
    cu = torch.tensor([0, 6, 8, 9, 11], dtype=torch.int32)
    metadata = prepare_metadata(q, None, None, cu, sp_size=2, sp_rank=1)
    compressed = torch.randn(1, 5, 2)
    keys = compressed[:, 3:].clone() if compact else compressed
    slots = torch.tensor([[[-1], [3], [-1], [-1], [4], [-1]]], dtype=torch.int32)
    output = packed_sparse_attention(q, torch.randn(1, 5, 2), keys, slots, torch.zeros(1),
                                     1.0, 2, metadata, window_size=128)
    factors = q.new_tensor([2, 2, 3, 2, 2, 0]).view(1, 6, 1, 1)
    torch.testing.assert_close(output, q * factors)
    torch.testing.assert_close(torch.autograd.grad(output.sum(), q)[0], factors.expand_as(q))


def test_regular_and_irregular_samples_share_one_shard_check(monkeypatch):
    metadata = metadata_from_segments(torch.tensor([[1, 1, 2, 2, 3, 3, 0]]))
    slots = torch.tensor([[[0, -1], [1, 0], [2, -1], [2, -1], [4, -1], [4, 5], [-1, -1]]])
    metadata.indexer_layout(7, 1)
    reads = []
    tolist = torch.Tensor.tolist

    def record(tensor):
        reads.append(tensor.shape)
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", record)
    regular, irregular = metadata.sparse_layout(7, 1, slots).groups
    metadata.validate_selection(7, slots, 1)
    assert reads == [(3,), (2, 7)]
    assert regular.originals == regular.blocks == [slice(0, 2), slice(4, 6)]
    assert irregular.originals == irregular.blocks == [slice(2, 4)]
    assert irregular.indices.shape == (2, 1, 1)


def test_irregular_tnd_chunks_reuse_global_prefix_storage(npu_dispatcher, config):
    calls = []
    config.text_config.compress_ratios = [0, 1, 1]
    model = TurboDeepseekV41ForCausalLM._from_config(config)
    model._bind_packed_attention(sp_group=None, sp_size=1, sp_rank=0)

    def sparse_flash_mla(q, kv, *_args, **_kwargs):
        assert _args[-2:] == (config.text_config.sliding_window - 1, 0)
        calls.append((kv.size(0), kv.untyped_storage().data_ptr()))
        return q

    npu_dispatcher({"sparse_flash_mla": sparse_flash_mla})
    width = 32
    geometry = metadata_from_segments(torch.ones(1, width, dtype=torch.long))
    q = torch.randn(1, width, 2, 512)
    kv = torch.randn(1, width, 512)
    compressed = torch.randn(1, width, 512)
    slots = torch.tensor([[[0, -1] if row % 2 == 0 else [0, 1] for row in range(width)]])
    result = model.layers[1].attn.inner_attention_ops(
        q, kv, None, compressed, slots, torch.zeros(2), metadata=geometry,
    )
    torch.testing.assert_close(result, q, rtol=0, atol=0)
    assert [rows for rows, _ in calls] == list(range(1, width + 1))
    assert {pointer for _, pointer in calls} == {kv.untyped_storage().data_ptr()}


def test_shared_topk_reuses_only_layout_across_layers(npu_dispatcher):
    metadata = metadata_from_segments(torch.tensor([[1, 1, 2, 2]]))
    slots = torch.tensor([[[-1, 0], [1, 0], [2, -1], [3, 2]]])
    calls = []

    def sparse_flash_mla(q, kv, compressed, indices, *args, **kwargs):
        if compressed is None:
            return q
        assert kv.data_ptr() == original_ptr and compressed.data_ptr() == compressed_ptr
        assert kwargs["cu_seq_lens_ori_kv"].tolist() == kwargs["cu_seq_lens_cmp_kv"].tolist() == [0, 2, 4]
        calls.append((indices, kwargs["cu_seq_lens_q"]))
        assert indices.squeeze(1).tolist() == [[0, -1], [0, 1]] * 2
        return q + kv + compressed

    npu_dispatcher({"sparse_flash_mla": sparse_flash_mla})
    q = torch.randn(1, 4, 1, 2, requires_grad=True)
    sinks = torch.zeros(1)
    for _ in range(2):
        kv, compressed = [torch.randn(1, 4, 2, requires_grad=True) for _ in range(2)]
        original_ptr, compressed_ptr = kv.data_ptr(), compressed.data_ptr()
        result = packed_sparse_attention(q, kv, compressed, slots, sinks, 1.0, 1, metadata, window_size=128)
        torch.testing.assert_close(result.squeeze(2), q.squeeze(2) + kv + compressed)
        for grad in torch.autograd.grad(result.sum(), (q, kv, compressed)):
            torch.testing.assert_close(grad, torch.ones_like(grad))
        window = packed_sparse_attention(q, kv, None, None, sinks, 1.0, 0, metadata, window_size=128)
        assert window.data_ptr() == q.data_ptr()
        torch.testing.assert_close(torch.autograd.grad(window.sum(), q)[0], torch.ones_like(q))
    assert all(a is b for a, b in zip(*calls, strict=True))
    assert slots[0, 1].tolist() == [1, 0]
    slots[0, 0, 0] = 1
    with pytest.raises(ValueError, match="noncausal"):
        packed_sparse_attention(q, kv, compressed, slots, sinks, 1.0, 1, metadata, window_size=128)
