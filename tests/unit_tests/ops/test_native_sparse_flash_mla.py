"""Packed MLA checks for sparse CSA and dense HCA compressed prefixes."""

import pytest
import torch

from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41InnerAttentionOps, get_window_topk_idxs
from torchturbo.ops import OpDispatcher, OpPolicy, registry
from torchturbo.runtime.cpu import CpuRuntime


@pytest.mark.parametrize("ratio", [2, 128])
def test_native_mla_right_aligned_prefixes(ratio):
    ops = OpDispatcher(device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
    torch.manual_seed(7)
    # Q covers the final three rows of one sample and all of the next.
    lengths = [2 * ratio + 1, 3]
    counts = [length // ratio for length in lengths]
    q = torch.randn(6, 2, 8, requires_grad=True)
    original = torch.randn(sum(lengths), 1, 8, requires_grad=True)
    compressed = torch.randn(sum(counts), 1, 8, requires_grad=True)
    sinks = torch.randn(2, requires_grad=True)
    picks = None
    if ratio == 2:
        # Include future, duplicate and unused slots. The last query of the
        # first sample selects block 1 alone, even though block 0 is visible.
        picks = torch.tensor([[0, 1], [1, 0], [1, 1], [-1, -1], [0, -1], [0, 0]], dtype=torch.int32)[:, None]
    output = ops.sparse_flash_mla(
        q, original, compressed, picks, torch.tensor([length % ratio for length in lengths]),
        sinks, 0.25, ratio, 2, 0, cu_seq_lens_q=torch.tensor([0, 3, 6]),
        cu_seq_lens_ori_kv=torch.tensor([0, lengths[0], sum(lengths)]),
        cu_seq_lens_cmp_kv=torch.tensor([0, counts[0], sum(counts)]),
    )
    expected = []
    for i, query in enumerate(q):
        sample = i // 3
        end = lengths[sample] - 2 + i % 3
        offset = sum(lengths[:sample])
        values = original[offset + max(0, end - 3):offset + end, 0]
        blocks = list(range(end // ratio))
        if ratio == 2 and i == 2:
            blocks = [1]
        selected = [sum(counts[:sample]) + block for block in blocks]
        values = torch.cat([values, compressed[selected, 0]])
        scores = torch.cat([(query @ values.T) * 0.25, sinks[:, None]], dim=-1)
        expected.append(scores.softmax(-1)[:, :-1] @ values)
    reference = torch.stack(expected)
    torch.testing.assert_close(output, reference)
    dy = torch.randn_like(q)
    variables = (q, original, compressed, sinks)
    torch.testing.assert_close(torch.autograd.grad(output, variables, dy), torch.autograd.grad(reference, variables, dy))


def test_padded_topk_preserves_bf16_attention_block_order():
    """The second sample's keys start in the second online-softmax block."""
    ops = OpDispatcher(device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
    torch.manual_seed(7)
    q = torch.randn(128, 2, 8, dtype=torch.bfloat16, requires_grad=True)
    original = torch.randn(128, 1, 8, dtype=q.dtype, requires_grad=True)
    compressed = torch.randn(64, 1, 8, dtype=q.dtype, requires_grad=True)
    sinks = torch.randn(2, requires_grad=True)
    cu = torch.tensor([0, 64, 128], dtype=torch.int32)
    rows = torch.arange(128)[:, None]
    visible = (rows % 64 + 1) // 2
    local = torch.arange(96, dtype=torch.int32)
    picks = torch.where(local < visible, local, -1)
    output = ops.sparse_flash_mla(
        q, original, compressed, picks[:, None], None, sinks, 8 ** -0.5, 2, 31, 0,
        cu_seq_lens_q=cu, cu_seq_lens_ori_kv=cu, cu_seq_lens_cmp_kv=cu // 2,
    )

    eager = DeepseekV41InnerAttentionOps(DeepseekV41TextConfig(head_dim=8, compress_ratios=[2]), 0)
    window = get_window_topk_idxs(32, 1, 128, q.device, rows.T // 64 + 1)
    blocks = torch.arange(64)
    global_ids = torch.where((blocks // 32 == rows // 64) & (blocks % 32 < visible), blocks, -1)
    reference = eager(q[None], original[:, 0][None], window, compressed[:, 0][None], global_ids[None], sinks)[0]
    torch.testing.assert_close(output, reference, atol=0, rtol=0)
    dy = torch.randn_like(q)
    inputs = (q, original, compressed, sinks)
    torch.testing.assert_close(
        torch.autograd.grad(output, inputs, dy), torch.autograd.grad(reference, inputs, dy), atol=0, rtol=0,
    )
