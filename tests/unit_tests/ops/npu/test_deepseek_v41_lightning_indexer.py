"""Exercise the two Ascend Indexer selection APIs against Native."""

import pytest
import torch

from torchturbo.models.deepseek_v41.attention import select_indexer_blocks
from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import (
    DeepseekV41TextConfig,
)
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Indexer
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata, prepare_metadata
from torchturbo.ops import get_or_create_ops, ops
from torchturbo.runtime import TurboDevice, get_device_runtime


def _indexer_device(candidate: bool) -> torch.device:
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("The Lightning Indexer requires NPU.")
    dispatcher = get_or_create_ops(device_runtime=runtime)
    assert dispatcher.get_impl("lightning_indexer_v2").op_spec().impl_name == "npu_lightning_indexer_v2"
    if candidate:
        assert dispatcher.get_impl("sparse_lightning_indexer").op_spec().impl_name == "npu_sparse_lightning_indexer"
    return runtime.device


@pytest.mark.parametrize("ratio,candidate", [(1, False), (2, False), (1, True)])
@pytest.mark.parametrize("sp_size,rank", [(1, 0), (4, 1), (4, 3)])
def test_fused_indexer_selects_only_the_valid_sample_blocks(ratio, candidate, sp_size, rank):
    device = _indexer_device(candidate)
    torch.manual_seed(1806)
    config = DeepseekV41TextConfig(
        num_hidden_layers=2, compress_ratios=[ratio, ratio],
        index_n_heads=32, index_head_dim=128, index_topk=512,
        candidate_source_layer_id=0 if candidate else -1,
        candidate_topk_blocks=64, candidate_block_size=8,
    )
    source = DeepseekV41Indexer(config, ratio, owns_k=True, is_candidate_source=candidate)
    bounds = torch.tensor([0, 7, 8, 13], dtype=torch.int32, device=device)
    nblocks = int((bounds.diff() // ratio).sum())
    q = (torch.randn(1, 16, 32, 128, device=device) * 0.1).to(torch.bfloat16)
    k = (torch.randn(1, nblocks, 128, device=device) * 0.1).to(torch.bfloat16)
    w = torch.randn(1, 16, 32, device=device).float()
    q = q.chunk(sp_size, dim=1)[rank]
    geometry = prepare_metadata(q, None, None, bounds, sp_size=sp_size, sp_rank=rank)
    w = w[:, geometry.query_span(q.size(1))]
    native, native_pool = source._select_blocks(q, w, k, None, geometry)
    actual, pool = select_indexer_blocks(source, q, w, k, None, geometry)

    def same_picks(expected, actual):
        assert actual.dtype == torch.int32
        torch.testing.assert_close(
            expected.int().sort(-1, descending=True).values,
            actual.sort(-1, descending=True).values[..., :expected.size(-1)],
            atol=0, rtol=0,
        )
        assert actual.ge(0).sum().item() == expected.ge(0).sum().item()

    same_picks(native, actual)
    if candidate:
        assert pool is not None and pool.numel() > 0
        consumer = DeepseekV41Indexer(config, ratio, owns_k=False, is_candidate_source=False)
        native, _ = consumer._select_blocks(q, w, k, native_pool, geometry)
        actual, _ = select_indexer_blocks(consumer, q, w, k, pool, geometry)
        same_picks(native, actual)


def test_candidate_pool_changes_the_consumers_top_512():
    device = _indexer_device(candidate=True)
    width, heads, dim = 640, 32, 128
    geometry = PackedAttentionMetadata.from_boundaries(torch.tensor([0, width], dtype=torch.int32, device=device), width)
    config = DeepseekV41TextConfig(
        num_hidden_layers=2, compress_ratios=[1, 1], index_n_heads=heads, index_head_dim=dim,
        index_topk=512, candidate_source_layer_id=0, candidate_topk_blocks=64, candidate_block_size=8,
    )
    source = DeepseekV41Indexer(config, 1, owns_k=True, is_candidate_source=True)
    consumer = DeepseekV41Indexer(config, 1, owns_k=False, is_candidate_source=False)
    keys = torch.zeros(1, width, dim, device=device, dtype=torch.bfloat16)
    blocks = torch.arange(width, device=device).div(8, rounding_mode="floor")
    keys[0, :, 0] = blocks + 1
    keys[0, :, 1] = 80 - blocks
    source_q = torch.zeros(1, width, heads, dim, device=device, dtype=torch.bfloat16)
    source_q[0, :, 0, 0] = 1
    consumer_q = torch.zeros_like(source_q)
    consumer_q[0, :, 0, 1] = 1
    weights = torch.ones(1, width, heads, device=device)
    native_source, native_pool = source._select_blocks(source_q, weights, keys, None, geometry)
    vendor_source, vendor_pool = select_indexer_blocks(source, source_q, weights, keys, None, geometry)
    native_consumer, _ = consumer._select_blocks(consumer_q, weights, keys, native_pool, geometry)
    vendor_consumer, _ = select_indexer_blocks(consumer, consumer_q, weights, keys, vendor_pool, geometry)
    no_pool, _ = select_indexer_blocks(consumer, consumer_q, weights, keys, None, geometry)
    expected_new = torch.arange(128, width, device=device)
    expected_old = torch.arange(512, device=device, dtype=torch.int32)
    for selected in (native_source, vendor_source, native_consumer, vendor_consumer):
        torch.testing.assert_close(selected[0, -1].sort().values, expected_new.to(selected.dtype), rtol=0, atol=0)
    torch.testing.assert_close(no_pool[0, -1].sort().values, expected_old, rtol=0, atol=0)

    # Exchange the public TND pool in both directions, independent of the model's reference mask.
    options = dict(
        cu_seqlens_q=geometry.cu_seqlens, cu_seqlens_k=geometry.cu_seqlens,
        cmp_residual_k=None, cmp_ratio=1, candidate_block_size=config.candidate_block_size,
    )
    key = keys[0].unsqueeze(1)
    _, torch_pool = ops.lightning_indexer_v2(
        source_q[0], key, weights[0], config.index_topk, candidate_topk_blocks=config.candidate_topk_blocks,
        impl="torch_lightning_indexer_v2", **options,
    )
    for pool, impl in ((torch_pool, "npu_sparse_lightning_indexer"), (vendor_pool, "torch_sparse_lightning_indexer")):
        selected = ops.sparse_lightning_indexer(
            consumer_q[0], key, weights[0], config.index_topk, pool, impl=impl, **options,
        )
        torch.testing.assert_close(selected[-1, 0].sort().values, expected_new.int(), rtol=0, atol=0)
