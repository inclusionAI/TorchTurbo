"""Unit tests for the shared MTP global shifting helper."""

import pytest
import torch

from torchturbo.models.modules.attention.ulysses import slice_input_tensor
from torchturbo.models.modules.mtp import prepare_mtp_inputs


def test_prepare_mtp_inputs_without_cu_seqlens_shifts_each_batch_row():
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])

    shifted, masks = prepare_mtp_inputs(ids, num_layers=2, pad_token_id=9)

    assert shifted.shape == (2, 2, 4)
    assert masks.shape == (2, 2, 4)
    assert shifted.tolist() == [
        [[2, 3, 4, 9], [6, 7, 8, 9]],
        [[3, 4, 9, 9], [7, 8, 9, 9]],
    ]
    assert masks.tolist() == [
        [[False, False, False, True], [False, False, False, True]],
        [[False, False, True, True], [False, False, True, True]],
    ]


def test_prepare_mtp_inputs_respects_packed_boundaries_and_sp_tail_padding():
    ids = torch.tensor([[10, 11, 12, 20, 21, 22, 0, 0]])
    cu = torch.tensor([0, 3, 6], dtype=torch.int32)

    shifted, masks = prepare_mtp_inputs(
        ids, num_layers=3, pad_token_id=99, cu_seq_lens_q=cu
    )

    assert shifted.shape == (3, 1, 8)
    assert shifted.tolist() == [
        [[11, 12, 99, 21, 22, 99, 99, 99]],
        [[12, 99, 99, 22, 99, 99, 99, 99]],
        [[99, 99, 99, 99, 99, 99, 99, 99]],
    ]
    assert masks.tolist() == [
        [[False, False, True, False, False, True, True, True]],
        [[False, True, True, False, True, True, True, True]],
        [[True, True, True, True, True, True, True, True]],
    ]


def test_prepare_mtp_inputs_handles_single_packed_sample():
    ids = torch.tensor([[4, 5, 6, 7]])
    cu = torch.tensor([0, 4], dtype=torch.int32)

    shifted, masks = prepare_mtp_inputs(
        ids, num_layers=2, pad_token_id=0, cu_seq_lens_q=cu
    )

    assert shifted.tolist() == [
        [[5, 6, 7, 0]],
        [[6, 7, 0, 0]],
    ]
    assert masks.tolist() == [
        [[False, False, False, True]],
        [[False, False, True, True]],
    ]


def test_prepare_mtp_inputs_handles_num_layers_ge_seq_len_and_none_pad():
    ids = torch.tensor([[1, 2]])

    shifted, masks = prepare_mtp_inputs(ids, num_layers=3, pad_token_id=None)

    assert shifted.shape == (3, 1, 2)
    assert shifted.tolist() == [
        [[2, 0]],
        [[0, 0]],
        [[0, 0]],
    ]
    assert masks.tolist() == [
        [[False, True]],
        [[True, True]],
        [[True, True]],
    ]


def test_prepare_mtp_inputs_uses_explicit_segment_ids():
    ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    segments = torch.tensor([[1, 1, 2, 2, 0], [1, 2, 2, 2, 0]])

    shifted, masks = prepare_mtp_inputs(
        ids, num_layers=2, pad_token_id=0, segment_ids=segments
    )

    assert shifted.tolist() == [
        [[2, 0, 4, 0, 0], [0, 8, 9, 0, 0]],
        [[0, 0, 0, 0, 0], [0, 9, 0, 0, 0]],
    ]
    assert masks.tolist() == [
        [[False, True, False, True, True], [True, False, False, True, True]],
        [[True, True, True, True, True], [True, False, True, True, True]],
    ]


@pytest.mark.parametrize("sp_rank", [0, 1])
def test_prepare_mtp_inputs_sp_slice_yields_contiguous_local_layers(
    monkeypatch, sp_rank
):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
    cu = torch.tensor([0, 3, 6], dtype=torch.int32)
    shifted, masks = prepare_mtp_inputs(
        ids, num_layers=2, pad_token_id=9, cu_seq_lens_q=cu
    )

    local_shifted = slice_input_tensor(shifted, dim=-1, group=None, rank=sp_rank)
    local_masks = slice_input_tensor(masks, dim=-1, group=None, rank=sp_rank)

    assert local_shifted.shape == (2, 1, 4)
    assert local_masks.shape == (2, 1, 4)
    for layer_ids, layer_mask in zip(local_shifted, local_masks, strict=True):
        assert layer_ids.is_contiguous()
        assert layer_mask.is_contiguous()
    expected_ids = (
        [[[2, 3, 9, 5]], [[3, 9, 9, 6]]]
        if sp_rank == 0
        else [[[6, 9, 9, 9]], [[9, 9, 9, 9]]]
    )
    assert local_shifted.tolist() == expected_ids
