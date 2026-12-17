"""Verify the shared-slot contract at a SWA boundary."""

import pytest
import torch

from torchturbo.models.deepseek_v41.npu import check_indexer_kernels
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Attention
from torchturbo.models.deepseek_v41.packed_metadata import metadata_from_segments
from torchturbo.models.deepseek_v41.npu import packed_sparse_attention
from torchturbo.models.deepseek_v41 import npu as sparse_attention


def test_fused_indexer_validates_candidate_block_count_before_kernel_load(config):
    config.text_config.candidate_source_layer_id = 1
    config.text_config.candidate_topk_blocks = 16
    with pytest.raises(ValueError, match="multiple of 64"):
        check_indexer_kernels(config.text_config)


def test_window_attention_does_not_consume_preceding_csa_slots(config):
    config.text_config.compress_ratios = [0, 2, 0]
    config.text_config.index_source_layer_ids = [1]
    attn = DeepseekV41Attention(config.text_config, 2)
    attn.init_weights(0.02)
    hidden_states = torch.randn(1, 5, config.text_config.hidden_size)
    mask = torch.ones(1, 5, dtype=torch.long)
    pos = torch.arange(5).unsqueeze(0)
    compressed = torch.randn(1, 2, config.text_config.head_dim, requires_grad=True)
    indices = torch.tensor([[[-1, -1], [0, -1], [0, -1], [0, 1], [0, 1]]])
    output, new_topk = attn(hidden_states, compressed, None, indices, None, mask, pos)
    reference, _ = attn(hidden_states, None, None, None, None, mask, pos)
    torch.testing.assert_close(output, reference, atol=0, rtol=0)
    assert new_topk is None
    assert torch.autograd.grad(output.sum(), compressed, allow_unused=True)[0] is None


def test_global_padding_placeholder_keeps_zero_gradient_edges():
    width = 8
    geometry = metadata_from_segments(torch.zeros(1, width, dtype=torch.long))
    q = torch.randn(1, width, 2, 512, requires_grad=True)
    kv = torch.randn(1, width, 512, requires_grad=True)
    compressed = torch.empty(1, 0, 512, requires_grad=True)
    sinks = torch.randn(2, requires_grad=True)
    output = packed_sparse_attention(q, kv, compressed, None, sinks, 512 ** -0.5, 2, geometry, 0)
    assert torch.count_nonzero(output) == 0
    for gradient in torch.autograd.grad(output.sum(), (q, kv, compressed, sinks)):
        assert torch.count_nonzero(gradient) == 0


def test_irregular_tnd_chunks_reuse_global_prefix_storage(monkeypatch):
    calls = []

    class Observe:
        @staticmethod
        def sparse_flash_mla(q, kv, *_args, **_kwargs):
            calls.append((kv.size(0), kv.untyped_storage().data_ptr()))
            return q

    monkeypatch.setattr(sparse_attention, "ops", Observe())
    width = 32
    geometry = metadata_from_segments(torch.ones(1, width, dtype=torch.long))
    q = torch.randn(1, width, 2, 512)
    kv = torch.randn(1, width, 512)
    compressed = torch.randn(1, width, 512)
    slots = torch.tensor([[[0, -1] if row % 2 == 0 else [0, 1] for row in range(width)]])
    result = packed_sparse_attention(q, kv, compressed, slots, torch.zeros(2), 512 ** -0.5, 1, geometry, 0)
    torch.testing.assert_close(result, q, rtol=0, atol=0)
    assert [rows for rows, _ in calls] == list(range(1, width + 1))
    assert {pointer for _, pointer in calls} == {kv.untyped_storage().data_ptr()}
