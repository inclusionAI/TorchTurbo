"""CPU contract tests for the bailing_vl_get_rope_index op.

Every expectation is compared against the modeling reference
``BailingMoeV3VLModel.get_rope_index`` (see tests.ops.bailing_vl_rope_reference);
the dispatcher selects the native PyTorch provider. The NPU Triton provider is
covered in tests/ops/npu/.
"""

from __future__ import annotations

import importlib
import random

import pytest
import torch

import torchturbo.runtime.runtime as runtime_impl
from tests.ops.bailing_vl_rope_reference import (
    RANDOM_ITERATIONS,
    RANDOM_SEED,
    modeling_get_rope_index,
    random_rope_case,
    rope_case_of_length,
)
from torchturbo.ops import OpPolicy, get_ops, get_or_create_ops
from torchturbo.runtime.cpu import CpuRuntime

IMAGE_TOKEN = 60
VIDEO_TOKEN = 61
ROPE_KWARGS = dict(
    image_token_id=IMAGE_TOKEN,
    video_token_id=VIDEO_TOKEN,
    spatial_merge_size=2,
    use_interleaved_frame_timestamp=False,
)


@pytest.fixture(autouse=True)
def _cpu_dispatch(monkeypatch):
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    monkeypatch.setattr(runtime_impl, "_SELECTED_RUNTIME", None)
    runtime_impl.is_device_available.cache_clear()
    get_or_create_ops(device_runtime=CpuRuntime(), default_policy=OpPolicy.AUTO)
    try:
        yield
    finally:
        runtime_impl.is_device_available.cache_clear()


def _dispatched(input_ids, **kwargs):
    return get_ops().bailing_vl_get_rope_index(
        input_ids, **{**ROPE_KWARGS, **kwargs}
    )


def _reference(input_ids, **kwargs):
    return modeling_get_rope_index(input_ids, **{**ROPE_KWARGS, **kwargs})


def _expected_single_image() -> torch.Tensor:
    # [text, image(1,4,4) -> merged 2x2, text]; image run starts at base 1.
    return torch.tensor(
        [
            [0, 1, 1, 1, 1, 2],
            [0, 1, 1, 2, 2, 2],
            [0, 1, 2, 1, 2, 2],
        ],
        dtype=torch.int64,
    )


def test_text_only_positions_and_zero_delta():
    input_ids = torch.tensor([[7, 8, 9]])

    positions, deltas = _dispatched(input_ids)

    expected_positions, expected_deltas = _reference(input_ids)
    assert positions.shape == (3, 1, 3)
    assert positions.dtype == input_ids.dtype
    assert deltas.dtype == input_ids.dtype
    assert positions[0].tolist() == [[0, 1, 2]]
    assert (positions[0] == positions[1]).all() and (positions[0] == positions[2]).all()
    assert deltas.tolist() == [[0]]
    torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
    torch.testing.assert_close(deltas, expected_deltas, rtol=0, atol=0)


def test_image_run_geometry():
    input_ids = torch.tensor([[2] + [IMAGE_TOKEN] * 4 + [3]])
    image_grid_thw = torch.tensor([[1, 4, 4]])

    positions, deltas = _dispatched(input_ids, image_grid_thw=image_grid_thw)

    expected = _expected_single_image()
    assert positions.view(3, -1).tolist() == expected.tolist()
    # Two text advances plus one media delta (2*t - 1 = 1) minus six tokens.
    assert deltas.tolist() == [[-3]]
    expected_positions, expected_deltas = _reference(
        input_ids, image_grid_thw=image_grid_thw
    )
    torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
    torch.testing.assert_close(deltas, expected_deltas, rtol=0, atol=0)


def test_dispatched_packed_case():
    input_ids = torch.tensor(
        [[2] + [IMAGE_TOKEN] * 4 + [3, 4] + [VIDEO_TOKEN] * 8 + [5]]
    )
    image_grid_thw = torch.tensor([[1, 4, 4]])
    video_grid_thw = torch.tensor([[2, 4, 4]])

    positions, deltas = _dispatched(
        input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
    )
    expected_positions, expected_deltas = _reference(
        input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
    )

    torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
    torch.testing.assert_close(deltas, expected_deltas, rtol=0, atol=0)


def test_explicit_impl_selection():
    input_ids = torch.tensor([[7, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN]])
    image_grid_thw = torch.tensor([[1, 4, 4]])

    positions, deltas = get_ops().bailing_vl_get_rope_index(
        input_ids,
        image_grid_thw=image_grid_thw,
        impl="torch_bailing_vl_get_rope_index",
        **ROPE_KWARGS,
    )

    assert positions.view(3, -1)[1:, 1:].tolist() == [[1, 1, 2, 2], [1, 2, 1, 2]]
    assert deltas.tolist() == [[-3]]
    expected_positions, expected_deltas = _reference(
        input_ids, image_grid_thw=image_grid_thw
    )
    torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
    torch.testing.assert_close(deltas, expected_deltas, rtol=0, atol=0)


def test_interleaved_video_expands_frames():
    input_ids = torch.tensor([[VIDEO_TOKEN] * 8])
    video_grid_thw = torch.tensor([[2, 4, 4]])

    dense, dense_deltas = _dispatched(input_ids, video_grid_thw=video_grid_thw)
    interleaved, interleaved_deltas = _dispatched(
        input_ids,
        video_grid_thw=video_grid_thw,
        use_interleaved_frame_timestamp=True,
    )

    # Dense video: one run advances time by 2*t - 1 = 3 across 8 tokens.
    assert dense.view(3, -1)[0].tolist() == [0, 0, 0, 0, 2, 2, 2, 2]
    assert dense_deltas.tolist() == [[-5]]
    # Interleaved: two one-frame runs, second frame starts at position 1.
    assert interleaved.view(3, -1)[0].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert interleaved_deltas.tolist() == [[-6]]
    for positions, deltas, kwargs in (
        (dense, dense_deltas, {}),
        (interleaved, interleaved_deltas, {"use_interleaved_frame_timestamp": True}),
    ):
        expected_positions, expected_deltas = _reference(
            input_ids, video_grid_thw=video_grid_thw, **kwargs
        )
        torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
        torch.testing.assert_close(deltas, expected_deltas, rtol=0, atol=0)


def test_segments_reset_positions_and_zero_segment():
    input_ids = torch.tensor([[5, 5, 5] + [IMAGE_TOKEN] * 4 + [5]])
    image_grid_thw = torch.tensor([[1, 4, 4]])
    segment_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])

    positions, deltas = _dispatched(
        input_ids, image_grid_thw=image_grid_thw, segment_ids=segment_ids
    )

    # Segment 0 keeps position 0 everywhere.
    assert positions.view(3, -1)[:, :3].tolist() == [[0, 0, 0]] * 3
    expected = _expected_single_image()
    # Segment 1 restarts the counter one below the single-image reference.
    assert positions.view(3, -1)[:, 3:7].tolist() == (expected[:, 1:5] - 1).tolist()
    assert positions.view(3, -1)[:, 7].tolist() == [1, 1, 1]
    assert deltas.tolist() == [[-3]]
    expected_positions, expected_deltas = _reference(
        input_ids, image_grid_thw=image_grid_thw, segment_ids=segment_ids
    )
    torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
    torch.testing.assert_close(deltas, expected_deltas, rtol=0, atol=0)


def test_multiple_batch_rows():
    input_ids = torch.tensor(
        [
            [7, 8, 9, 10],
            [2] + [IMAGE_TOKEN] * 2 + [3],
        ]
    )
    # Grid merges to h=1, w=2: a two-token image run with a width spread.
    image_grid_thw = torch.tensor([[1, 2, 4]])

    positions, deltas = _dispatched(input_ids, image_grid_thw=image_grid_thw)

    assert positions.shape == (3, 2, 4)
    assert positions[0, 0].tolist() == [0, 1, 2, 3]
    assert positions[0, 1].tolist() == [0, 1, 1, 2]
    assert positions[1, 1].tolist() == [0, 1, 1, 2]
    assert positions[2, 1].tolist() == [0, 1, 2, 2]
    assert deltas.tolist() == [[0], [-1]]
    expected_positions, expected_deltas = _reference(
        input_ids, image_grid_thw=image_grid_thw
    )
    torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
    torch.testing.assert_close(deltas, expected_deltas, rtol=0, atol=0)


def test_non_contiguous_input():
    # Strided view: the image run sits fully inside the sliced columns.
    base = torch.tensor(
        [[IMAGE_TOKEN] * 4 + [9, 9], [7, 8, 9, 10, 11, 12]], dtype=torch.int64
    )
    assert not base[:, :4].is_contiguous()
    input_ids = base[:, :4]
    image_grid_thw = torch.tensor([[1, 4, 4]])

    positions, deltas = _dispatched(input_ids, image_grid_thw=image_grid_thw)

    expected_positions, expected_deltas = _reference(
        input_ids, image_grid_thw=image_grid_thw
    )
    torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
    torch.testing.assert_close(deltas, expected_deltas, rtol=0, atol=0)


def test_empty_input_returns_zeros():
    """Empty sequences short-circuit to zeros on both providers.

    Not compared against modeling: the reference itself crashes on zero-length
    rows (``row[0]``), so this is an op-level guard contract.
    """
    input_ids = torch.zeros((1, 0), dtype=torch.int64)

    positions, deltas = _dispatched(input_ids)

    assert positions.shape == (3, 1, 0)
    assert deltas.shape == (1, 1)
    assert deltas.tolist() == [[0]]
    explicit_positions, explicit_deltas = get_ops().bailing_vl_get_rope_index(
        input_ids, impl="torch_bailing_vl_get_rope_index", **ROPE_KWARGS
    )
    torch.testing.assert_close(positions, explicit_positions, rtol=0, atol=0)
    torch.testing.assert_close(deltas, explicit_deltas, rtol=0, atol=0)


@pytest.mark.parametrize(
    "input_ids, grids, message",
    [
        (
            torch.tensor([[IMAGE_TOKEN] * 4]),
            {"image_grid_thw": None},
            "Media patch tokens require a matching grid_thw entry.",
        ),
        (
            torch.tensor([[IMAGE_TOKEN] * 3]),
            {"image_grid_thw": torch.tensor([[1, 4, 4]])},
            "Media patch token count does not match grid_thw.",
        ),
        (
            torch.tensor([[5, 6]]),
            {"image_grid_thw": torch.tensor([[1, 2, 2]])},
            "Unused media grid entries do not match the token batch.",
        ),
    ],
    ids=["missing-grid", "count-mismatch", "unused-grid"],
)
def test_error_messages(input_ids, grids, message):
    # The modeling reference must raise the identical contract first.
    with pytest.raises(ValueError, match=message):
        _reference(input_ids, **grids)
    with pytest.raises(ValueError, match=message):
        _dispatched(input_ids, **grids)


@pytest.mark.parametrize(
    "seq_length",
    [1, 64, 1024, 8192, 32768, 131072],
    ids=["1-token", "64-token", "1k-token", "8k-token", "32k-token", "128k-token"],
)
def test_length_range(seq_length):
    """Packed sequence lengths from 1 token up to 128k."""
    case = rope_case_of_length(seq_length, seed=RANDOM_SEED + seq_length)
    expected_positions, expected_deltas = modeling_get_rope_index(**case)
    positions, deltas = get_ops().bailing_vl_get_rope_index(
        case["input_ids"],
        case["image_grid_thw"],
        case["video_grid_thw"],
        case["segment_ids"],
        image_token_id=case["image_token_id"],
        video_token_id=case["video_token_id"],
        spatial_merge_size=case["spatial_merge_size"],
        use_interleaved_frame_timestamp=case["use_interleaved_frame_timestamp"],
    )
    torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
    torch.testing.assert_close(deltas, expected_deltas, rtol=0, atol=0)


def test_random_packed_cases():
    """1000 randomized packed VL sequences vs the modeling reference."""
    rng = random.Random(RANDOM_SEED)
    for _ in range(RANDOM_ITERATIONS):
        case = random_rope_case(rng)
        expected_positions, expected_deltas = modeling_get_rope_index(**case)
        positions, deltas = get_ops().bailing_vl_get_rope_index(
            case["input_ids"],
            case["image_grid_thw"],
            case["video_grid_thw"],
            case["segment_ids"],
            image_token_id=case["image_token_id"],
            video_token_id=case["video_token_id"],
            spatial_merge_size=case["spatial_merge_size"],
            use_interleaved_frame_timestamp=case["use_interleaved_frame_timestamp"],
        )
        torch.testing.assert_close(positions, expected_positions, rtol=0, atol=0)
        torch.testing.assert_close(deltas, expected_deltas, rtol=0, atol=0)
