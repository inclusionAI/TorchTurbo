"""Compare the CANN Indexer KL backward with a small differentiable reference."""

import pytest
import torch

from torchturbo.models.deepseek_v41.npu import indexer_kl_sum, packed_indexer_kl_sum
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import TurboDevice, get_device_runtime


@pytest.mark.parametrize("mass", [1.0, 0.4])
@pytest.mark.parametrize("ratio", [1, 2])
def test_indexer_kl_vendor_gradients(mass, ratio):
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("The Indexer KL gradient kernel requires NPU.")
    import cann_ops_transformer as vendor

    get_or_create_ops(device_runtime=runtime)
    device = runtime.device
    torch.manual_seed(1806)
    tokens, heads, dim, topk = 12, 32, 128, 512
    key_count = tokens // ratio
    query = (torch.randn(tokens, heads, dim, device=device) * 0.1).to(torch.bfloat16)
    key = (torch.randn(key_count, 1, dim, device=device) * 0.1).to(torch.bfloat16)
    weights = torch.randn(tokens, heads, device=device) * 0.3
    indices = torch.full((tokens, 1, topk), -1, dtype=torch.int32)
    targets = torch.zeros((tokens, 1, topk))
    for row in range(tokens):
        count = (row + 1) // ratio
        if count:
            indices[row, 0, :count] = torch.arange(count, dtype=torch.int32)
            targets[row, 0, :count] = torch.arange(1, count + 1) * (2 * mass / (count * (count + 1)))
    targets[6].zero_()
    indices, targets = indices.to(device), targets.to(device)
    q_cu = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    k_cu = torch.tensor([0, key_count], dtype=torch.int32, device=device)
    residual = torch.zeros(1, dtype=torch.int32, device=device) if ratio > 1 else None
    options = {
        "cu_seqlens_q": q_cu, "cu_seqlens_k": k_cu, "cmp_residual_k": residual,
        "layout_q": "TND", "layout_k": "TND", "mask_mode": 3, "cmp_ratio": ratio,
    }
    metadata = vendor.sparse_lightning_indexer_kl_loss_grad_metadata(
        heads, 1, dim, batch_size=1, max_seqlen_q=tokens, max_seqlen_k=key_count,
        topk=topk, **options,
    )
    dq, dk, dw, actual_softmax = vendor.sparse_lightning_indexer_kl_loss_grad(
        query, key, weights, indices, targets, metadata=metadata, **options,
    )

    q, k, w = [t.detach().clone().requires_grad_() for t in (query, key, weights)]
    selected = indices[:, 0, :key_count]
    target = targets[:, 0, :key_count]
    visible = selected >= 0
    keys = k[:, 0].float()[selected.clamp_min(0).long()]
    scores = (torch.einsum("thd,tkd->thk", q.float(), keys).relu() * w.unsqueeze(-1)).sum(dim=1)
    scores = scores.masked_fill(~visible, -torch.inf)
    scores = torch.where(visible.any(dim=-1, keepdim=True), scores, 0.0)
    log_p = scores.log_softmax(-1).masked_fill(~visible, 0)
    loss = -(target * log_p).sum()
    expected = torch.autograd.grad(loss, (q, k, w))
    # Swap sparse slots and targets together, including a leading invalid slot.
    vendor_inputs = [t.detach().clone().requires_grad_() for t in (query, key, weights)]
    actual_loss = indexer_kl_sum(
        *vendor_inputs, indices.flip(-1), targets.flip(-1),
        query_cu=q_cu, key_cu=k_cu, key_residual=residual, ratio=ratio,
        max_query=tokens, max_key=key_count,
    )
    expected_loss = loss + torch.xlogy(target, target).sum()
    torch.testing.assert_close(actual_loss, expected_loss, atol=4e-3, rtol=4e-2)
    wrapper_grads = torch.autograd.grad(actual_loss, vendor_inputs)
    expected_p = log_p.exp().masked_fill(~visible, 0)
    torch.testing.assert_close(actual_softmax[:, 0, :key_count][visible], expected_p[visible], atol=2e-3, rtol=2e-2)
    for name, actual, ref in zip(("query", "key", "weights"), (dq, dk, dw), expected, strict=True):
        assert torch.isfinite(actual).all(), name
        torch.testing.assert_close(
            actual.float(), ref.float(), atol=4e-4, rtol=4e-2,
            msg=lambda message: f"{name}: {message}",
        )
    for actual, ref in zip(wrapper_grads, expected, strict=True):
        torch.testing.assert_close(actual.float(), ref.float(), atol=4e-4, rtol=4e-2)
    split_inputs = [t.detach().clone().requires_grad_() for t in (query, key, weights)]
    geometry = PackedAttentionMetadata.from_boundaries(q_cu, tokens)
    supervision = torch.ones(1, tokens, dtype=torch.bool, device=device)
    supervision[:, 6] = False
    split = []
    for rank in range(2):
        span = geometry.query_shard(2, rank).token_slice
        local_q, global_k, local_weights = split_inputs[0][span], split_inputs[1], split_inputs[2][span]
        split.append(packed_indexer_kl_sum(
            local_q.unsqueeze(0), global_k.squeeze(1).unsqueeze(0), local_weights.unsqueeze(0),
            indices[:, 0][span].unsqueeze(0), targets[:, 0][span].unsqueeze(0),
            supervision[:, span], geometry, ratio=ratio, sp_rank=rank,
        ))
    split_loss = sum(split)
    torch.testing.assert_close(split_loss, expected_loss, atol=4e-3, rtol=4e-2)
    for actual, ref in zip(torch.autograd.grad(split_loss, split_inputs), expected, strict=True):
        torch.testing.assert_close(actual.float(), ref.float(), atol=4e-4, rtol=4e-2)
