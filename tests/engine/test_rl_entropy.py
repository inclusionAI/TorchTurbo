"""Gradient and value checks for the built-in packed RL entropy path."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchturbo.adapters.rl.packed import gather_logprobs_entropy
from torchturbo.engine import TorchTurboEngine


def test_gather_logprobs_entropy_preserves_policy_gradients():
    logits = torch.tensor(
        [[1.0, 0.0, -1.0], [0.5, 1.5, 0.0], [-1.0, 0.0, 2.0]], requires_grad=True
    )
    labels = torch.tensor([1, 0, 2])
    logp, entropy = gather_logprobs_entropy(
        logits, labels, temperature=0.8, chunk_size=2, entropy_requires_grad=True
    )
    metric_logp, metric_entropy = gather_logprobs_entropy(
        logits, labels, temperature=0.8, chunk_size=2, entropy_requires_grad=False
    )

    torch.testing.assert_close(metric_logp, logp)
    torch.testing.assert_close(metric_entropy, entropy)
    assert not metric_entropy.requires_grad
    assert metric_entropy.grad_fn is None
    assert metric_logp.requires_grad
    entropy_grad = torch.autograd.grad(entropy.mean(), logits, retain_graph=True)[0]
    assert entropy_grad.abs().sum() > 0
    policy_grad = torch.autograd.grad(-logp.mean(), logits)[0]
    assert policy_grad.abs().sum() > 0
    torch.testing.assert_close(torch.autograd.grad(-metric_logp.mean(), logits)[0], policy_grad)


def _check_packed_step(sp_group=None, **options):
    sp_size = dist.get_world_size(sp_group) if sp_group is not None else 1
    rank = dist.get_rank(sp_group) if sp_group is not None else 0
    engine = object.__new__(TorchTurboEngine)
    engine.get_sp_info = lambda: {"sp_size": sp_size, "sp_group": sp_group}
    engine.get_dp_info = lambda: {"dp_size": 1, "dp_group": None}
    weight = torch.tensor(
        [[0.2, 0.4, -0.5], [0.1, 0.0, 0.8], [-0.2, 0.5, 0.6]], requires_grad=True
    )
    engine.model = lambda input_ids: (weight[input_ids],)

    # Pack [0, 1] and [2, 0, 2] with one trailing pad. The second sequence crosses ranks.
    ids = torch.tensor([0, 1, 2, 0, 2, 0])
    padded = {"input_ids": ids.chunk(sp_size)[rank].unsqueeze(0), "_pad_length": 1}
    if sp_size > 1:
        padded["_sp_pad_size"] = 1
        padded["_input_ids_rolled"] = ids.roll(-1).chunk(sp_size)[rank]
    original = {"cu_seqlens": torch.tensor([0, 2, 5]), "ppo_loss_mask": torch.ones(3)}

    # Only the transitions 0 -> 1, 2 -> 0 and 0 -> 2 contribute to the loss.
    ref = weight[[0, 2, 0]].log_softmax(dim=-1)
    ref_logp = ref[torch.arange(3), [1, 0, 2]]
    ref_entropy = -(ref.exp() * ref).sum(dim=-1)
    requires_grad = options.get("entropy_requires_grad", True)

    def loss_fn(logprobs, entropy, mb_input):
        torch.testing.assert_close(logprobs, ref_logp)
        torch.testing.assert_close(entropy, ref_entropy)
        assert logprobs.requires_grad
        assert entropy.requires_grad is requires_grad
        loss = -logprobs.mean()
        if requires_grad:
            loss = loss - 0.01 * entropy.mean()
        return loss

    engine.forward_backward_batch(
        [{"orig_mb": original, "padded_mb": padded}],
        process_fn=None,
        loss_fn=loss_fn,
        loss_weight_fn=lambda mb: mb["ppo_loss_mask"].sum(),
        **options,
    )
    if sp_size > 1:
        # Each rank owns the embedding lookups for its local tokens.
        dist.all_reduce(weight.grad, group=sp_group)
    ref_loss = -ref_logp.mean()
    if requires_grad:
        ref_loss = ref_loss - 0.01 * ref_entropy.mean()
    torch.testing.assert_close(weight.grad, torch.autograd.grad(ref_loss, weight)[0])


@pytest.mark.parametrize(
    "options",
    [{}, {"entropy_requires_grad": True}, {"entropy_requires_grad": False}],
    ids=["default", "regularization", "metric-only"],
)
def test_forward_backward_batch_entropy(options):
    _check_packed_step(**options)


def _sp_entropy_worker(rank, init_file):
    dist.init_process_group(
        "gloo", store=dist.FileStore(init_file, 2), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        for flag in (False, True):
            _check_packed_step(dist.group.WORLD, entropy_requires_grad=flag)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not (dist.is_available() and dist.is_gloo_available()), reason="Gloo is required"
)
def test_forward_backward_batch_entropy_sp(tmp_path):
    mp.spawn(_sp_entropy_worker, args=(str(tmp_path / "entropy_gloo"),), nprocs=2)
