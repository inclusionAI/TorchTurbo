"""Exercise the two Ascend Indexer selection APIs against Native."""

import pytest
import torch

from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.npu import check_indexer_kernels, select_indexer_blocks
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Indexer
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import SequenceParallelContext
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import TurboDevice, get_device_runtime


@pytest.mark.parametrize("ratio,candidate", [(1, False), (2, False), (1, True)])
def test_fused_indexer_selects_only_the_valid_sample_blocks(ratio, candidate):
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("The Lightning Indexer requires NPU.")
    get_or_create_ops(device_runtime=runtime)
    device = runtime.device
    torch.manual_seed(1806)
    config = DeepseekV41TextConfig(
        num_hidden_layers=2, compress_ratios=[ratio, ratio],
        index_n_heads=32, index_head_dim=128, index_topk=512,
        candidate_source_layer_id=0 if candidate else -1,
        candidate_topk_blocks=64, candidate_block_size=8,
    )
    check_indexer_kernels(config)
    source = DeepseekV41Indexer(config, ratio, owns_k=True, is_candidate_source=candidate)
    source.sequence_parallel = SequenceParallelContext(None, 1, 0)
    bounds = torch.tensor([0, 7, 8, 13], dtype=torch.int32, device=device)
    geometry = PackedAttentionMetadata.from_boundaries(bounds, 16)
    nblocks = int((bounds.diff() // ratio).sum())
    q = (torch.randn(1, 16, 32, 128, device=device) * 0.1).to(torch.bfloat16)
    k = (torch.randn(1, nblocks, 128, device=device) * 0.1).to(torch.bfloat16)
    w = torch.randn(1, 16, 32, device=device).float()
    native, native_pool = source._select_blocks(q, w, k, None, geometry.segment_ids, geometry.position_ids)
    actual, pool = select_indexer_blocks(source, q, w, k, None, geometry.segment_ids, geometry.position_ids)

    def same_picks(expected, actual):
        torch.testing.assert_close(
            expected.sort(-1, descending=True).values,
            actual.sort(-1, descending=True).values[..., :expected.size(-1)],
            atol=0, rtol=0,
        )
        assert actual.ge(0).sum().item() == expected.ge(0).sum().item()

    same_picks(native, actual)
    if candidate:
        assert pool is not None and pool.numel() > 0
        consumer = DeepseekV41Indexer(config, ratio, owns_k=False, is_candidate_source=False)
        consumer.sequence_parallel = SequenceParallelContext(None, 1, 0)
        native, _ = consumer._select_blocks(q, w, k, native_pool, geometry.segment_ids, geometry.position_ids)
        actual, _ = select_indexer_blocks(consumer, q, w, k, pool, geometry.segment_ids, geometry.position_ids)
        same_picks(native, actual)


def test_candidate_pool_changes_the_consumers_top_512():
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("The Lightning Indexer requires NPU.")
    get_or_create_ops(device_runtime=runtime)
    device = runtime.device
    width, heads, dim = 640, 32, 128
    geometry = PackedAttentionMetadata.from_boundaries(torch.tensor([0, width], dtype=torch.int32, device=device), width)
    config = DeepseekV41TextConfig(
        num_hidden_layers=2, compress_ratios=[1, 1], index_n_heads=heads, index_head_dim=dim,
        index_topk=512, candidate_source_layer_id=0, candidate_topk_blocks=64, candidate_block_size=8,
    )
    check_indexer_kernels(config)
    source = DeepseekV41Indexer(config, 1, owns_k=True, is_candidate_source=True)
    consumer = DeepseekV41Indexer(config, 1, owns_k=False, is_candidate_source=False)
    source.sequence_parallel = consumer.sequence_parallel = SequenceParallelContext(None, 1, 0)
    keys = torch.zeros(1, width, dim, device=device, dtype=torch.bfloat16)
    blocks = torch.arange(width, device=device).div(8, rounding_mode="floor")
    keys[0, :, 0] = blocks + 1
    keys[0, :, 1] = 80 - blocks
    source_q = torch.zeros(1, width, heads, dim, device=device, dtype=torch.bfloat16)
    source_q[0, :, 0, 0] = 1
    consumer_q = torch.zeros_like(source_q)
    consumer_q[0, :, 0, 1] = 1
    weights = torch.ones(1, width, heads, device=device)
    packed = geometry.segment_ids, geometry.position_ids
    native_source, native_pool = source._select_blocks(source_q, weights, keys, None, *packed)
    vendor_source, vendor_pool = select_indexer_blocks(source, source_q, weights, keys, None, *packed)
    native_consumer, _ = consumer._select_blocks(consumer_q, weights, keys, native_pool, *packed)
    vendor_consumer, _ = select_indexer_blocks(consumer, consumer_q, weights, keys, vendor_pool, *packed)
    no_pool, _ = select_indexer_blocks(consumer, consumer_q, weights, keys, None, *packed)
    expected_new = torch.arange(128, width, device=device)
    expected_old = torch.arange(512, device=device)
    for selected in (native_source, vendor_source, native_consumer, vendor_consumer):
        torch.testing.assert_close(selected[0, -1].sort().values, expected_new, rtol=0, atol=0)
    torch.testing.assert_close(no_pool[0, -1].sort().values, expected_old, rtol=0, atol=0)
