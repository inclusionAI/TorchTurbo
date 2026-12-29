"""CANN MLA forward/backward against the locked Native attention path."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from torchturbo.models.deepseek_v41.attention import packed_sparse_attention
from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import (
    DeepseekV41TextConfig,
)
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41InnerAttentionOps,
    get_window_topk_idxs,
)
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata, prepare_metadata
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import TurboDevice, get_device_runtime


@pytest.mark.parametrize("ratio", [0, 1, 2, 4])
@pytest.mark.parametrize("sp_size", [1, 2, 4])
def test_packed_attention_query_shards(ratio, sp_size):
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("CANN MLA requires the NPU runtime.")
    dispatcher = get_or_create_ops(device_runtime=runtime)
    assert dispatcher.get_impl("sparse_flash_mla").op_spec().impl_name == "npu_sparse_flash_mla"
    device = runtime.device
    torch.manual_seed(77)
    bounds = [0, 9, 16, 18]
    width = 24
    metadata = PackedAttentionMetadata.from_boundaries(
        torch.tensor(bounds, device=device, dtype=torch.int32), width,
    )
    q = (torch.randn(1, width, 2, 512, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_()
    kv = (torch.randn(1, width, 512, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_()
    sinks = (torch.randn(2, device=device) * 0.2).requires_grad_()
    compressed = indices = None
    variables = [q, kv, sinks]
    if ratio:
        block_counts = [(b - a) // ratio for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
        compressed = torch.randn(1, sum(block_counts), 512, device=device, dtype=q.dtype) * 0.1
        compressed.requires_grad_()
        variables.append(compressed)
        rows = [[-1] * 5 for _ in range(width)]
        offset = 0
        for left, right, count in zip(bounds[:-1], bounds[1:], block_counts, strict=True):
            for local_query in range(right - left):
                picks = list(range(offset, offset + (local_query + 1) // ratio, 2))[:5]
                rows[left + local_query][:len(picks)] = picks
            offset += count
        indices = torch.tensor([rows], device=device, dtype=torch.int32)

    config = DeepseekV41TextConfig(num_hidden_layers=1, head_dim=512, compress_ratios=[ratio])
    eager = DeepseekV41InnerAttentionOps(config, 0)
    window = get_window_topk_idxs(config.sliding_window, 1, width, q.device, metadata.segment_ids)
    reference = eager(q, kv, window, compressed, indices, sinks)
    if compressed is not None:
        reference = reference + eager(q * 0.7, kv * 0.8, window, compressed, indices.flip(-1), sinks)
    outputs = []
    for rank, local_q in enumerate(q.chunk(sp_size, dim=1)):
        local = prepare_metadata(local_q, None, None, metadata.cu_seqlens, sp_size=sp_size, sp_rank=rank)
        span = local.query_span(local_q.size(1))
        picks = indices[:, span] if indices is not None else None
        args = (local_q, kv, compressed, picks, sinks, 512 ** -0.5, ratio, local)
        output = checkpoint(packed_sparse_attention, *args, window_size=config.sliding_window, use_reentrant=False)
        if compressed is not None:
            output = output + packed_sparse_attention(
                local_q * 0.7, kv * 0.8, compressed, picks.flip(-1), sinks,
                512 ** -0.5, ratio, local, window_size=config.sliding_window,
            )
        outputs.append(output)
    actual = torch.cat(outputs, dim=1)
    dy = torch.randn_like(actual) * 0.1
    actual_grads = torch.autograd.grad(actual, variables, dy)
    reference_grads = torch.autograd.grad(reference, variables, dy)
    assert torch.count_nonzero(actual[:, 18:]) == 0
    torch.testing.assert_close(actual, reference, rtol=0.03, atol=0.003)
    torch.testing.assert_close(actual_grads, reference_grads, rtol=0.03, atol=0.003)
