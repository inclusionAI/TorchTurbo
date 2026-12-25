import torch
import torch.distributed as dist

from torchturbo.engine.loss_normalization import compute_supervised_token_normalizer


def test_compute_supervised_token_normalizer_uses_sp_and_world(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)

    assert compute_supervised_token_normalizer(208, 16) == 26.0
    assert compute_supervised_token_normalizer(torch.tensor(208), 16) == 26


def test_compute_supervised_token_normalizer_rejects_invalid_scalar():
    try:
        compute_supervised_token_normalizer(0, 16)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("zero supervised tokens must be rejected")
