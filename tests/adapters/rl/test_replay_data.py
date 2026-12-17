"""Token-aligned routing replay metadata for packed RL."""

import pytest
import torch

from torchturbo.adapters.rl.packed import prepare_packed_mb_inputs
from torchturbo.adapters.rl.sp import pad_and_slice_replay_expert_ids


@pytest.mark.parametrize("sp_size", [1, 2, 4])
@pytest.mark.parametrize("tokens", [1, 7])
def test_replay_shards_use_backend_length(monkeypatch, sp_size, tokens):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: sp_size)
    ids = torch.tensor([[[0, 255], [2, 3]]], dtype=torch.uint8).repeat(tokens, 1, 1)
    for layout in (ids, ids[None], ids.flatten(1), ids.flatten(1)[None]):
        shards = []
        for rank in range(sp_size):
            info = {"sp_size": sp_size, "sp_rank": rank, "sp_group": object()}
            shards.append(pad_and_slice_replay_expert_ids(layout, tokens, 8, info))
        full = torch.cat(shards).reshape(8, 2, 2)
        assert torch.equal(full[:tokens], ids.long())
        assert (full[tokens:] == -1).all()


def test_replay_rejects_token_mismatch_before_padding():
    with pytest.raises(ValueError, match="token"):
        pad_and_slice_replay_expert_ids(torch.zeros(8, 3, 2), 7, 8, {"sp_size": 1})


def test_replay_is_context_only_and_reusable():
    full = torch.zeros(7, 3, 2, dtype=torch.long)
    local = full[:4]
    item = {
        "orig_mb": {"rollout_expert_ids": full},
        "padded_mb": {"input_ids": torch.arange(8)[None], "rollout_expert_ids": local},
    }
    for _ in range(2):
        inputs, ctx = prepare_packed_mb_inputs(item)
        assert "rollout_expert_ids" not in inputs
        assert ctx["rollout_expert_ids"] is local
        assert ctx["mb_input"]["rollout_expert_ids"] is full
