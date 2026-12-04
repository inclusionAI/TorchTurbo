"""Unit tests for the SP CE helper (adapters/rl/packed.py)."""
import pytest
import torch
import torch.nn.functional as F

from torchturbo.adapters.rl.packed import compute_ce_loss_sp
from torchturbo.ops import OpPolicy, get_or_create_ops
from torchturbo.runtime import runtime as runtime_module
from torchturbo.runtime.cpu import CpuRuntime

# compute_ce_loss_sp dispatches CE through the device ops dispatcher; a plain
# CPU runtime with the NATIVE policy is enough for these tests.
_runtime = CpuRuntime()
runtime_module._SELECTED_RUNTIME = _runtime
get_or_create_ops(device_runtime=_runtime, default_policy=OpPolicy.NATIVE)


class TestComputeCeLossSp:
    def test_sp1_matches_plain_cross_entropy(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 5, 11)
        labels = torch.tensor([[1, 2, -100, 4, 5], [3, -100, -100, 7, 8]])
        ce_sum, valid = compute_ce_loss_sp(logits, labels, sp_size=1, sp_group=None, sp_rank=0)
        expected = F.cross_entropy(
            logits.reshape(-1, 11), labels.reshape(-1), ignore_index=-100, reduction="sum"
        )
        assert torch.allclose(ce_sum, expected)
        assert valid.item() == 7.0

    def test_shape_mismatch_rejected(self):
        with pytest.raises(ValueError, match=r"\[batch, local_tokens"):
            compute_ce_loss_sp(
                torch.randn(4, 11), torch.zeros(4, dtype=torch.long),
                sp_size=1, sp_group=None, sp_rank=0,
            )

    def test_pad_mismatch_rejected(self):
        logits = torch.randn(1, 3, 7)
        labels = torch.tensor([[1, 2, 3]])
        with pytest.raises(RuntimeError, match="padding"):
            compute_ce_loss_sp(
                logits, labels, sp_size=1, sp_group=None, sp_rank=0, sp_pad_size=2
            )

    def test_sp_without_group_rejected(self):
        logits = torch.randn(1, 2, 5)
        labels = torch.tensor([[1, 2]])
        with pytest.raises(RuntimeError, match="sp_group is missing"):
            compute_ce_loss_sp(logits, labels, sp_size=2, sp_group=None, sp_rank=0)
