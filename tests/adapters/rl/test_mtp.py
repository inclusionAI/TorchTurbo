"""Unit tests for the packed MTP target helpers (torchturbo.adapters.rl.mtp)."""
import pytest
import torch

from torchturbo.adapters.rl.mtp import (
    build_packed_mtp_targets,
    count_packed_mtp_valid_tokens,
)


def _reference_build(input_ids, ppo_loss_mask, cu_seqlens, head_index):
    """Straight-line per-sequence reference (the pre-vectorization loop)."""
    labels = torch.zeros_like(input_ids)
    valid = torch.zeros_like(input_ids, dtype=torch.bool)
    target_offset = head_index + 2
    mask_offset = head_index + 1
    mask_cursor = 0
    for start_t, end_t in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        start = int(start_t)
        end = int(end_t)
        length = end - start
        predict_count = max(length - target_offset, 0)
        if predict_count:
            labels[start : start + predict_count] = input_ids[start + target_offset : end]
            valid[start : start + predict_count] = ppo_loss_mask[
                mask_cursor + mask_offset : mask_cursor + length - 1
            ].bool()
        mask_cursor += max(length - 1, 0)
    return labels, valid


def test_label_shift_matches_documented_example():
    input_ids = torch.tensor([10, 11, 12, 13, 20, 21])
    cu_seqlens = torch.tensor([0, 4, 6])
    mask = torch.tensor([1, 0, 1, 1])

    labels0, valid0 = build_packed_mtp_targets(input_ids, mask, cu_seqlens, 0)
    assert labels0.tolist()[:2] == [12, 13]
    assert valid0.tolist()[:2] == [False, True]

    labels1, valid1 = build_packed_mtp_targets(input_ids, mask, cu_seqlens, 1)
    assert labels1.tolist()[0] == 13
    assert valid1.tolist()[0] is True

    _, valid2 = build_packed_mtp_targets(input_ids, mask, cu_seqlens, 2)
    assert not valid2.any()


def test_no_cross_sequence_leak():
    input_ids = torch.tensor([10, 11, 20, 21, 22])
    cu_seqlens = torch.tensor([0, 2, 5])
    mask = torch.tensor([1, 1, 1])

    labels, valid = build_packed_mtp_targets(input_ids, mask, cu_seqlens, 0)
    # Position 1 (last token of sequence one) must not target sequence two.
    assert not valid[1]
    # Position 2 (first token of sequence two) targets 22, never 11.
    assert valid[2] and labels[2] == 22


def test_short_sequences_produce_no_targets():
    input_ids = torch.tensor([10, 20])
    cu_seqlens = torch.tensor([0, 1, 2])
    mask = torch.zeros(0, dtype=torch.long)
    for head in range(3):
        labels, valid = build_packed_mtp_targets(input_ids, mask, cu_seqlens, head)
        assert not valid.any()
        assert not labels.any()


def test_negative_head_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        build_packed_mtp_targets(
            torch.tensor([1, 2]), torch.tensor([1]), torch.tensor([0, 2]), -1
        )


def test_mask_length_mismatch_rejected():
    with pytest.raises(ValueError, match="does not match packed sequence lengths"):
        build_packed_mtp_targets(
            torch.tensor([1, 2, 3]),
            torch.tensor([1, 1, 1, 1]),
            torch.tensor([0, 3]),
            0,
        )


def test_cu_seqlens_not_covering_input_rejected():
    with pytest.raises(ValueError, match="does not cover input_ids"):
        build_packed_mtp_targets(
            torch.tensor([1, 2, 3]),
            torch.tensor([1, 1]),
            torch.tensor([0, 2]),
            0,
        )


def test_vectorized_matches_reference_loop():
    torch.manual_seed(0)
    for _ in range(50):
        n_seq = int(torch.randint(1, 8, (1,)))
        lengths = torch.randint(1, 12, (n_seq,))
        cu_seqlens = torch.zeros(n_seq + 1, dtype=torch.long)
        cu_seqlens[1:] = torch.cumsum(lengths, 0)
        input_ids = torch.randint(0, 100, (int(cu_seqlens[-1]),))
        mask = torch.randint(0, 2, (int(torch.clamp(lengths - 1, min=0).sum()),))
        for head in range(4):
            ref_labels, ref_valid = _reference_build(input_ids, mask, cu_seqlens, head)
            labels, valid = build_packed_mtp_targets(input_ids, mask, cu_seqlens, head)
            assert torch.equal(labels, ref_labels)
            assert torch.equal(valid, ref_valid)


def test_count_matches_build_per_head():
    torch.manual_seed(1)
    lengths = torch.tensor([5, 1, 8, 3])
    cu_seqlens = torch.zeros(5, dtype=torch.long)
    cu_seqlens[1:] = torch.cumsum(lengths, 0)
    mask = torch.randint(0, 2, (int(torch.clamp(lengths - 1, min=0).sum()),))
    input_ids = torch.randint(0, 100, (int(cu_seqlens[-1]),))

    counts = count_packed_mtp_valid_tokens(mask, cu_seqlens, 3)
    for head in range(3):
        _, valid = build_packed_mtp_targets(input_ids, mask, cu_seqlens, head)
        assert counts[head].item() == float(valid.sum())


def test_count_rejects_nonpositive_heads():
    with pytest.raises(ValueError, match="positive"):
        count_packed_mtp_valid_tokens(
            torch.tensor([1, 1]), torch.tensor([0, 3]), 0
        )
