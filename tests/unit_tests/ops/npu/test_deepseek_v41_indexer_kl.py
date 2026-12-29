"""Compare packed Indexer KL loss and gradients with a dense PyTorch reference."""

import pytest
import torch

from torchturbo.models.deepseek_v41.attention import packed_indexer_kl_sum
from torchturbo.models.deepseek_v41.packed_metadata import prepare_metadata
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import TurboDevice, get_device_runtime


@pytest.mark.parametrize("mass", [1.0, 0.4])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("sp_size", [1, 2])
def test_indexer_kl_vendor_gradients(mass, ratio, sp_size):
    runtime = get_device_runtime()
    if runtime.turbo_device is not TurboDevice.NPU:
        pytest.skip("The Indexer KL gradient kernel requires NPU.")
    dispatcher = get_or_create_ops(device_runtime=runtime)
    assert dispatcher.get_impl("sli_kl_loss").op_spec().impl_name == "npu_sli_kl_loss"
    device = runtime.device
    torch.manual_seed(1806)
    tokens, heads, dim, topk = 12, 32, 128, 512
    key_count = tokens // ratio
    q = (torch.randn(tokens, heads, dim, device=device) * 0.1).bfloat16().requires_grad_()
    k = (torch.randn(key_count, dim, device=device) * 0.1).bfloat16().requires_grad_()
    w = (torch.randn(tokens, heads, device=device) * 0.3).requires_grad_()
    supervised = torch.ones(1, tokens, dtype=torch.bool, device=device)
    supervised[:, 6] = False
    indices = torch.full((1, tokens, topk), -1, dtype=torch.int32)
    targets = torch.zeros((1, tokens, topk))
    for row in range(tokens):
        count = (row + 1) // ratio
        if count:
            indices[0, row, :count] = torch.arange(count, dtype=torch.int32)
            targets[0, row, :count] = torch.arange(1, count + 1) * (2 * mass / (count * (count + 1)))
    indices, targets = indices.to(device), targets.to(device)
    visible = indices[0, :, :key_count] >= 0
    targets = targets * supervised.unsqueeze(-1)
    target = targets[0, :, :key_count]
    scores = ((q.float() @ k.float().T).relu() * w.unsqueeze(-1)).sum(dim=1)
    scores = scores.masked_fill(~visible, -torch.inf)
    scores = torch.where(visible.any(dim=-1, keepdim=True), scores, 0.0)
    log_p = scores.log_softmax(-1).masked_fill(~visible, 0)
    normalized = torch.nn.functional.normalize(target, p=1, dim=-1)
    expected = (torch.xlogy(target, normalized) - target * log_p).sum()

    bounds = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    # Reverse slots to exercise paired sorting of valid indices and targets.
    losses = []
    for rank, local_q in enumerate(q[None].chunk(sp_size, dim=1)):
        local = prepare_metadata(local_q, None, None, bounds, sp_size=sp_size, sp_rank=rank)
        span = local.query_span(local_q.size(1))
        losses.append(packed_indexer_kl_sum(
            local_q, k[None], w[None, span], indices[:, span].flip(-1), targets[:, span].flip(-1),
            local, ratio=ratio,
        ))
    actual = sum(losses)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-2)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (q, k, w)), torch.autograd.grad(expected, (q, k, w)), atol=4e-4, rtol=4e-2,
    )
