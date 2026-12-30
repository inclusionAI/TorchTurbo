"""Packed RL targets, sequence-parallel CE and auxiliary loss integration."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from torchturbo.adapters.rl import (
    build_packed_mtp_targets,
    compute_ce_loss_sp,
    count_packed_mtp_valid_tokens,
    packed,
)
from torchturbo.engine import TorchTurboEngine
from torchturbo.ops import OpDispatcher, registry
from torchturbo.runtime.cpu import CpuRuntime


@pytest.fixture
def cpu_ops(monkeypatch):
    monkeypatch.setattr(packed, "ops", OpDispatcher(device_runtime=CpuRuntime(), registry=registry))


@pytest.mark.parametrize(
    "head, mask, expected",
    [
        (0, [1] * 5, [12, 13, -100, -100, -100, 32, -100, -100]),
        (0, [1, 1, 0, 1, 1], [12, -100, -100, -100, -100, 32, -100, -100]),
        (1, [1] * 5, [13, -100, -100, -100, -100, -100, -100, -100]),
        (1, [1, 1, 0, 1, 1], [-100] * 8),
        (2, [1] * 5, [-100] * 8),
    ],
)
def test_packed_targets_feed_sp_ce_directly(cpu_ops, head, mask, expected):
    ids = torch.tensor([10, 11, 12, 13, 20, 30, 31, 32])
    cu = torch.tensor([0, 4, 5, 8], dtype=torch.int32)
    response = torch.tensor(mask) * 0.5
    labels, valid = build_packed_mtp_targets(ids, response, cu, head)
    assert labels.tolist() == expected
    torch.testing.assert_close(valid, labels.ne(-100))

    logits = torch.randn(1, 8, 33, requires_grad=True)
    loss, count = compute_ce_loss_sp(logits, labels[None], sp_size=1, sp_group=None, sp_rank=0)
    torch.testing.assert_close(loss, F.cross_entropy(logits[0], labels, reduction="sum"))
    torch.testing.assert_close(count, count_packed_mtp_valid_tokens(response, cu, head + 1)[head])
    assert count == valid.sum()
    loss.backward()
    assert not logits.grad[0, ~valid].any()


@pytest.mark.parametrize(
    "boundaries, head, message",
    [([0, 3], -1, "non-negative"), ([0, 2], 0, "cover"), ([0, 1, 2, 3], 0, "mask")],
)
def test_invalid_packed_targets(boundaries, head, message):
    with pytest.raises(ValueError, match=message):
        build_packed_mtp_targets(torch.arange(3), torch.ones(2), torch.tensor(boundaries), head)


@pytest.mark.parametrize(
    "sp_size, pad, length, error",
    [(2, 0, 3, "sp_group"), (1, 1, 3, "padding"), (1, 0, 2, "sequence shards")],
)
def test_invalid_sp_ce_metadata(sp_size, pad, length, error):
    with pytest.raises(RuntimeError, match=error):
        compute_ce_loss_sp(
            torch.randn(1, length, 5), torch.zeros(1, 3, dtype=torch.long),
            sp_size=sp_size, sp_group=None, sp_rank=0, sp_pad_size=pad,
        )


def test_packed_policy_and_mtp_gradients_match_response_tokens(cpu_ops):
    policy, first, second = (nn.Embedding(10, 10) for _ in range(3))

    def forward(input_ids):
        return SimpleNamespace(
            logits=policy(input_ids), mtp_logits=(first(input_ids), second(input_ids))
        )

    def batch(ids, cu, mask):
        return {
            "input_ids": torch.tensor(ids),
            "cu_seqlens": torch.tensor(cu),
            "ppo_loss_mask": torch.tensor(mask, dtype=torch.bool),
        }

    batches = [
        batch([1, 2, 3, 4, 5, 6, 7], [0, 4, 7], [0, 0, 1, 1, 1]),
        batch([8, 9, 0], [0, 3], [1, 1]),
    ]
    totals = sum(
        count_packed_mtp_valid_tokens(mb["ppo_loss_mask"], mb["cu_seqlens"], 2)
        for mb in batches
    )

    def auxiliary_loss(outputs, ctx, loss_multiplier):
        mb = ctx["mb_input"]
        losses = []
        for head, logits in enumerate(outputs.mtp_logits):
            labels, _ = build_packed_mtp_targets(
                mb["input_ids"], mb["ppo_loss_mask"], mb["cu_seqlens"], head
            )
            loss, _ = compute_ce_loss_sp(logits, labels[None], sp_size=1, sp_group=None, sp_rank=0)
            losses.append(loss / totals[head].clamp_min(1))
        return 0.1 * loss_multiplier * sum(losses)

    engine = object.__new__(TorchTurboEngine)
    engine.model = forward
    engine.get_sp_info = lambda: {"sp_size": 1}
    engine.get_dp_info = lambda: {"dp_size": 1}
    engine.forward_backward_batch(
        [{"orig_mb": mb, "padded_mb": {"input_ids": mb["input_ids"][None]}} for mb in batches],
        process_fn=None,
        loss_fn=lambda logprobs, entropy, mb_input: -logprobs[mb_input["ppo_loss_mask"]].mean(),
        loss_weight_fn=lambda mb: mb["ppo_loss_mask"].sum(),
        auxiliary_loss_fn=auxiliary_loss,
    )

    # Enumerate source and response token pairs independently of the packed helpers.
    reference = F.cross_entropy(
        policy(torch.tensor([3, 5, 6, 8, 9])), torch.tensor([4, 6, 7, 9, 0])
    )
    reference += 0.1 * F.cross_entropy(first(torch.tensor([2, 5, 8])), torch.tensor([4, 7, 0]))
    reference += 0.1 * F.cross_entropy(second(torch.tensor([1])), torch.tensor([4]))
    weights = (policy.weight, first.weight, second.weight)
    expected = torch.autograd.grad(reference, weights)
    torch.testing.assert_close(tuple(w.grad for w in weights), expected)
