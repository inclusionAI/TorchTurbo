import pytest
import torch
from torch.nn.functional import cross_entropy

from torchturbo.adapters.rl.packed import compute_ce_loss_sp


def test_sp1_ce_sum_and_count(native_cpu_ops):
    logits = torch.randn(1, 3, 5)
    labels = torch.tensor([[1, -100, 2]])
    loss, count = compute_ce_loss_sp(logits, labels, sp_size=1, sp_group=None, sp_rank=0)
    torch.testing.assert_close(loss, cross_entropy(logits[0], labels[0], reduction="sum"))
    assert count.item() == 2


@pytest.mark.parametrize("sp_size, pad, error", [(2, 0, "sp_group"), (1, 1, "padding")])
def test_invalid_sp_ce_metadata(sp_size, pad, error):
    with pytest.raises(RuntimeError, match=error):
        compute_ce_loss_sp(
            torch.randn(1, 3, 5), torch.zeros(1, 3, dtype=torch.long),
            sp_size=sp_size, sp_group=None, sp_rank=0, sp_pad_size=pad,
        )
