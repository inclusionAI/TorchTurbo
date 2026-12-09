"""NPU alignment tests for the bailing_vl_get_rope_index op.

The dispatched Triton implementation is compared against the modeling
reference (see tests/ops/bailing_vl_rope_reference) for packed VL sequences,
including 1000 randomized cases.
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
from torchturbo.ops import OpPolicy, get_or_create_ops
from torchturbo.runtime.npu import NpuRuntime

pytest.importorskip("torch_npu")
pytest.importorskip("triton")

IMAGE_TOKEN = 60
VIDEO_TOKEN = 61
ROPE_KWARGS = dict(
    image_token_id=IMAGE_TOKEN,
    video_token_id=VIDEO_TOKEN,
    spatial_merge_size=2,
    use_interleaved_frame_timestamp=False,
)


@pytest.fixture
def npu_dispatch(monkeypatch):
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    monkeypatch.setattr(runtime_impl, "_SELECTED_RUNTIME", None)
    runtime_impl.is_device_available.cache_clear()
    return get_or_create_ops(
        device_runtime=NpuRuntime(), default_policy=OpPolicy.AUTO
    )


def _reference(case: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return modeling_get_rope_index(**case)


def _dispatched_case(dispatcher, case: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return dispatcher.bailing_vl_get_rope_index(
        case["input_ids"].to("npu"),
        None if case.get("image_grid_thw") is None
        else case["image_grid_thw"].to("npu"),
        None if case.get("video_grid_thw") is None
        else case["video_grid_thw"].to("npu"),
        None if case.get("segment_ids") is None
        else case["segment_ids"].to("npu"),
        image_token_id=case["image_token_id"],
        video_token_id=case["video_token_id"],
        spatial_merge_size=case["spatial_merge_size"],
        use_interleaved_frame_timestamp=case["use_interleaved_frame_timestamp"],
    )


def _assert_aligned(dispatcher, case):
    expected_positions, expected_deltas = _reference(case)
    actual_positions, actual_deltas = _dispatched_case(dispatcher, case)

    assert actual_positions.device.type == "npu"
    assert actual_deltas.device.type == "npu"
    torch.testing.assert_close(
        actual_positions.cpu(), expected_positions, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual_deltas.cpu(), expected_deltas, rtol=0, atol=0
    )


def test_npu_auto_policy_selects_triton_impl(npu_dispatch):
    impl = npu_dispatch.get_impl("bailing_vl_get_rope_index")
    assert impl.op_spec().impl_name == "triton_bailing_vl_get_rope_index"


@pytest.mark.parametrize(
    "case_name, build_case",
    [
        ("text-only", lambda: (torch.tensor([[5, 6, 7, 8]]), {})),
        (
            "single-image",
            lambda: (
                torch.tensor([[2] + [IMAGE_TOKEN] * 64 + [3]]),
                {"image_grid_thw": torch.tensor([[1, 16, 16]])},
            ),
        ),
        (
            "multi-image-mixed",
            lambda: (
                torch.tensor(
                    [[2] + [IMAGE_TOKEN] * 16 + [3, 4] + [IMAGE_TOKEN] * 64 + [5, 6]]
                ),
                {
                    "image_grid_thw": torch.tensor(
                        [[1, 8, 8], [1, 16, 16]]
                    )
                },
            ),
        ),
        (
            "dense-video",
            lambda: (
                torch.tensor([[9] + [VIDEO_TOKEN] * 32 + [10]]),
                {"video_grid_thw": torch.tensor([[2, 8, 8]])},
            ),
        ),
        (
            "interleaved-video",
            lambda: (
                torch.tensor([[9] + [VIDEO_TOKEN] * 32 + [10]]),
                {"video_grid_thw": torch.tensor([[2, 8, 8]])},
            ),
        ),
        (
            "segments",
            lambda: (
                torch.tensor([[5, 5, 5] + [IMAGE_TOKEN] * 16 + [5, 6]]),
                {
                    "image_grid_thw": torch.tensor([[1, 8, 8]]),
                    "segment_ids": torch.tensor([[0, 0, 0] + [1] * 18]),
                },
            ),
        ),
    ],
)
def test_npu_packed_cases(
    npu_dispatch, case_name, build_case
):
    input_ids, grids = build_case()
    rope_kwargs = dict(ROPE_KWARGS)
    if case_name == "interleaved-video":
        rope_kwargs["use_interleaved_frame_timestamp"] = True
    case = {"input_ids": input_ids, **grids, **rope_kwargs}
    _assert_aligned(npu_dispatch, case)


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
def test_npu_error_messages(
    npu_dispatch, input_ids, grids, message
):
    case = {"input_ids": input_ids, **grids, **ROPE_KWARGS}
    with pytest.raises(ValueError, match=message):
        _reference(case)
    with pytest.raises(ValueError, match=message):
        _dispatched_case(npu_dispatch, case)


def test_npu_decode_survives_foreign_current_device(npu_dispatch):
    """Tensor device and current device may differ in pipeline contexts."""
    if torch.npu.device_count() < 2:
        pytest.skip("requires at least two NPU devices")
    case = {
        "input_ids": torch.tensor(
            [[2] + [IMAGE_TOKEN] * 64 + [3]], device="npu:0"
        ),
        "image_grid_thw": torch.tensor([[1, 16, 16]], device="npu:0"),
        "video_grid_thw": None,
        "segment_ids": None,
        **ROPE_KWARGS,
    }

    previous = torch.npu.current_device()
    try:
        torch.npu.set_device(1)
        positions, deltas = _dispatched_case(npu_dispatch, case)
        torch.npu.synchronize(0)
    finally:
        torch.npu.set_device(previous)

    expected_positions, expected_deltas = _reference(case)
    torch.testing.assert_close(positions.cpu(), expected_positions, rtol=0, atol=0)
    torch.testing.assert_close(deltas.cpu(), expected_deltas, rtol=0, atol=0)


def test_npu_empty_input_returns_zeros(npu_dispatch):
    """Empty sequences short-circuit to zeros on the Triton provider.

    Not compared against modeling: the reference itself crashes on zero-length
    rows (``row[0]``), so this is an op-level guard contract.
    """
    input_ids = torch.zeros((1, 0), dtype=torch.int64, device="npu")
    positions, deltas = _dispatched_case(
        npu_dispatch,
        {
            "input_ids": input_ids,
            **ROPE_KWARGS,
        },
    )
    assert positions.shape == (3, 1, 0)
    assert deltas.shape == (1, 1)
    assert deltas.tolist() == [[0]]


@pytest.mark.parametrize(
    "seq_length",
    [1, 64, 1024, 8192, 32768, 131072],
    ids=["1-token", "64-token", "1k-token", "8k-token", "32k-token", "128k-token"],
)
def test_npu_length_range(npu_dispatch, seq_length):
    """Packed sequence lengths from 1 token up to 128k."""
    case = rope_case_of_length(seq_length, seed=RANDOM_SEED + seq_length)
    _assert_aligned(npu_dispatch, case)


def test_npu_random_packed_cases(npu_dispatch):
    """1000 randomized packed VL sequences vs the modeling reference.

    Replays the CPU randomized suite (same seed) so the Triton provider is
    validated against identical sequences and layouts.
    """
    rng = random.Random(RANDOM_SEED)
    for _ in range(RANDOM_ITERATIONS):
        case = random_rope_case(rng)
        _assert_aligned(npu_dispatch, case)
