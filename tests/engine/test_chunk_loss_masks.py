"""Unit test for chunk_loss weight_grad_masks stream routing."""
import torch

from torchturbo.models.modules.loss.chunk_loss import chunk_loss
from torchturbo.ops import OpPolicy, get_or_create_ops
from torchturbo.runtime import runtime as runtime_module
from torchturbo.runtime.cpu import CpuRuntime

# chunk_loss dispatches CE through the device ops dispatcher; a plain CPU
# runtime with the NATIVE policy is enough for this test.
_runtime = CpuRuntime()
runtime_module._SELECTED_RUNTIME = _runtime
get_or_create_ops(device_runtime=_runtime, default_policy=OpPolicy.NATIVE)


def test_masked_stream_routes_weight_grad_but_keeps_hidden_grad():
    torch.manual_seed(0)
    hidden_dim, vocab = 8, 16
    head = torch.nn.Linear(hidden_dim, vocab, bias=False)

    h_main = torch.randn(2, 6, hidden_dim, requires_grad=True)
    h_mtp = torch.randn(2, 6, hidden_dim, requires_grad=True)
    labels = [torch.randint(0, vocab, (2, 6)), torch.randint(0, vocab, (2, 6))]

    total, _ = chunk_loss(
        [h_main, h_mtp],
        labels,
        lm_head=head,
        normalizers=[12.0, 12.0],
        loss_scaling_factors=[1.0, 0.1],
        weight_grad_masks=[True, False],
        chunk_size=4,
    )
    total.backward()
    grad = head.weight.grad

    # masked two-stream weight grad == main stream alone
    head1 = torch.nn.Linear(hidden_dim, vocab, bias=False)
    head1.weight.data.copy_(head.weight.data)
    h_main1 = h_main.detach().clone().requires_grad_(True)
    total1, _ = chunk_loss(
        [h_main1], labels[:1], lm_head=head1,
        normalizers=[12.0], loss_scaling_factors=[1.0], chunk_size=4,
    )
    total1.backward()
    assert torch.allclose(grad, head1.weight.grad)

    # the mask only routes the weight grad; the MTP hidden still learns
    assert h_mtp.grad is not None and h_mtp.grad.abs().sum() > 0

    # and an unmasked run differs
    head_all = torch.nn.Linear(hidden_dim, vocab, bias=False)
    head_all.weight.data.copy_(head.weight.data)
    total_all, _ = chunk_loss(
        [h_main.detach().clone().requires_grad_(True),
         h_mtp.detach().clone().requires_grad_(True)],
        labels,
        lm_head=head_all,
        normalizers=[12.0, 12.0],
        loss_scaling_factors=[1.0, 0.1],
        weight_grad_masks=None,
        chunk_size=4,
    )
    total_all.backward()
    assert not torch.allclose(head_all.weight.grad, grad)
