"""CANN MLA forward/backward against the locked Native attention path."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41InnerAttentionOps,
    get_window_topk_idxs,
)
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.models.deepseek_v41.npu import check_mla_kernels, packed_sparse_attention
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import TurboDevice, get_device_runtime


@pytest.mark.parametrize("ratio", [0, 1, 2, 4])
@pytest.mark.parametrize("sp_size", [1, 2, 4])
def test_packed_attention_query_shards(ratio, sp_size):
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("CANN MLA requires the NPU runtime.")
    get_or_create_ops(device_runtime=runtime)
    check_mla_kernels()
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

    eager = DeepseekV41InnerAttentionOps(
        DeepseekV41TextConfig(num_hidden_layers=1, head_dim=512, compress_ratios=[ratio]), 0,
    )
    window = get_window_topk_idxs(128, 1, width, q.device, metadata.segment_ids)
    reference = eager(q, kv, window, compressed, indices, sinks)
    if compressed is not None:
        reference = reference + eager(q * 0.7, kv * 0.8, window, compressed, indices.flip(-1), sinks)
    outputs = []
    for rank in range(sp_size):
        span = metadata.query_shard(sp_size, rank).token_slice
        picks = indices[:, span] if indices is not None else None
        args = (q[:, span], kv, compressed, picks, sinks, 512 ** -0.5, ratio, metadata, rank)
        output = checkpoint(packed_sparse_attention, *args, use_reentrant=False)
        if compressed is not None:
            output = output + packed_sparse_attention(
                q[:, span] * 0.7, kv * 0.8, compressed, picks.flip(-1), sinks,
                512 ** -0.5, ratio, metadata, rank,
            )
        outputs.append(output)
    actual = torch.cat(outputs, dim=1)
    if sp_size == 1:
        independent = []
        block_start = 0
        for left, right in zip(bounds[:-1], bounds[1:], strict=True):
            length = right - left
            sample = PackedAttentionMetadata.from_boundaries(
                torch.tensor([0, length], device=device, dtype=torch.int32), length,
            )
            blocks = picks = None
            if ratio:
                count = length // ratio
                blocks = compressed[:, block_start:block_start + count]
                picks = indices[:, left:right]
                picks = torch.where(picks >= 0, picks - block_start, -1)
                block_start += count
            operands = (q[:, left:right], kv[:, left:right], blocks, picks, sinks, 512 ** -0.5, ratio, sample, 0)
            value = packed_sparse_attention(*operands)
            if ratio:
                value = value + packed_sparse_attention(
                    operands[0] * 0.7, operands[1] * 0.8, blocks, picks.flip(-1),
                    sinks, 512 ** -0.5, ratio, sample, 0,
                )
            independent.append(value)
        torch.testing.assert_close(actual[:, :18], torch.cat(independent, dim=1), rtol=0.03, atol=0.003)
    dy = torch.randn_like(actual) * 0.1
    actual_grads = torch.autograd.grad(actual, variables, dy)
    reference_grads = torch.autograd.grad(reference, variables, dy)
    assert torch.count_nonzero(actual[:, 18:]) == 0
    for name, fused, native in zip(
        ["output", "Q gradient", "original KV gradient", "sink gradient", "shared KV gradient"],
        (actual, *actual_grads), (reference, *reference_grads),
    ):
        torch.testing.assert_close(
            fused.float(), native.float(), rtol=0.03, atol=0.003,
            msg=lambda message: f"{name}: {message}",
        )
