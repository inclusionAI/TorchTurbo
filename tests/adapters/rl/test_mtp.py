import pytest
import torch

from torchturbo.adapters.rl.mtp import build_packed_mtp_targets, count_packed_mtp_valid_tokens


@pytest.mark.parametrize(
    ("head", "labels", "valid"),
    [
        (0, [12, 13, 0, 0, 0, 32, 0, 0], [True, False, False, False, False, True, False, False]),
        (1, [13, 0, 0, 0, 0, 0, 0, 0], [False] * 8),
        (2, [0] * 8, [False] * 8),
    ],
)
def test_targets_respect_packed_boundaries_and_response_mask(head, labels, valid):
    ids = torch.tensor([10, 11, 12, 13, 20, 30, 31, 32])
    mask = torch.tensor([True, True, False, True, True], dtype=torch.float32) * 0.5
    cu = torch.tensor([0, 4, 5, 8])
    actual_labels, actual_valid = build_packed_mtp_targets(ids, mask, cu, head)
    assert actual_labels.tolist() == labels
    assert actual_valid.tolist() == valid
    assert count_packed_mtp_valid_tokens(mask, cu, head + 1)[head].item() == sum(valid)


@pytest.mark.parametrize(
    ("boundaries", "head", "message"),
    [([0, 3], -1, "non-negative"), ([0, 2], 0, "cover"), ([0, 1, 2, 3], 0, "mask")],
)
def test_invalid_packed_targets(boundaries, head, message):
    with pytest.raises(ValueError, match=message):
        build_packed_mtp_targets(torch.arange(3), torch.ones(2), torch.tensor(boundaries), head)
