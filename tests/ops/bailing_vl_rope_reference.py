"""Golden reference for bailing_vl_get_rope_index tests.

The op's semantics live in ``BailingMoeV3VLModel.get_rope_index``; this harness
runs that unpatched method unbound against a stub carrying only the
``_vl_config`` attributes it reads, so the native CPU and NPU Triton providers
are both validated against the modeling code they replace.
"""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import torch

from torchturbo.models.bailing_moe_v3_vl.modeling_bailing_moe_v3_vl import (
    BailingMoeV3VLModel,
)

#: Fixed seed so the CPU and NPU randomized suites replay identical cases.
RANDOM_SEED = 20261209

#: Number of randomized comparisons against the modeling reference.
RANDOM_ITERATIONS = 1000


def modeling_get_rope_index(
    input_ids: torch.Tensor,
    image_grid_thw: torch.Tensor | None = None,
    video_grid_thw: torch.Tensor | None = None,
    segment_ids: torch.Tensor | None = None,
    *,
    image_token_id: int,
    video_token_id: int,
    spatial_merge_size: int,
    use_interleaved_frame_timestamp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the unpatched modeling ``get_rope_index`` on CPU."""
    # The method reads only these four config attributes; a stub avoids
    # materializing the full VL model.
    stub = SimpleNamespace(
        _vl_config=SimpleNamespace(
            image_token_id=image_token_id,
            video_token_id=video_token_id,
            vision_config=SimpleNamespace(spatial_merge_size=spatial_merge_size),
            text_config=SimpleNamespace(
                use_interleaved_frame_timestamp=use_interleaved_frame_timestamp
            ),
        )
    )
    return BailingMoeV3VLModel.get_rope_index(
        stub,
        input_ids.cpu(),
        image_grid_thw=None if image_grid_thw is None else image_grid_thw.cpu(),
        video_grid_thw=None if video_grid_thw is None else video_grid_thw.cpu(),
        segment_ids=None if segment_ids is None else segment_ids.cpu(),
    )


def rope_case_of_length(seq_length: int, seed: int = 0) -> dict[str, Any]:
    """Build one deterministic packed VL case of exactly ``seq_length`` tokens.

    Packs multiple sub-sequences (incl. zero-labelled) and large grids into the
    length, so cases stay well-formed from 1 token up to 128k.
    """
    rng = random.Random(seed)
    merge = 2
    image_token_id = 60
    video_token_id = 61
    text_pool = [7, 8, 9, 10, 11, 12, 13, 14]
    use_interleaved = seq_length >= 8192

    candidates = [1, 16, 64, 256, 1024, 4096, 16384, 65536]

    def grid_for(room: int, is_image: bool) -> tuple[list[int], int]:
        """Pick a grid whose merged token count fits ``room``."""
        for target in reversed(candidates):
            if target > room:
                continue
            side = merge * int(target**0.5)
            if (side // merge) ** 2 != target:
                continue
            t = 1
            if not is_image:
                t = rng.choice([1, 2, 4])
                while t * target > room:
                    t //= 2
                if t == 0:
                    continue
                target *= t
            return [t, side, side], target
        return None, 0

    image_grids: list[list[int]] = []
    video_grids: list[list[int]] = []
    ids_rows: list[list[int]] = []
    seg_rows: list[list[int]] = []
    for row_index in range(2):
        row: list[int] = []
        segs: list[int] = []
        n_segments = rng.randint(2, 4) if seq_length >= 1024 else 1
        for seg_index in range(n_segments):
            if len(row) >= seq_length:
                break
            room_total = seq_length - len(row)
            seg_len = (
                room_total // (n_segments - seg_index)
                + rng.randint(0, max(0, room_total // (n_segments - seg_index) // 2))
            )
            seg_len = max(1, min(seg_len, seq_length - len(row)))
            seg_start = len(row)
            seg_label = rng.choice([0, 1, 1, 2]) if row_index else rng.choice(
                [1, 1, 2, 3]
            )
            while len(row) < seg_start + seg_len:
                room = seg_start + seg_len - len(row)
                if rng.random() < 0.4 or room < 64:
                    row.extend(rng.choice(text_pool) for _ in range(room))
                else:
                    is_image = rng.random() < 0.5
                    grid, num_tokens = grid_for(room, is_image)
                    if grid is None:
                        row.extend(rng.choice(text_pool) for _ in range(room))
                    else:
                        (image_grids if is_image else video_grids).append(grid)
                        token = image_token_id if is_image else video_token_id
                        row.extend(token for _ in range(num_tokens))
            segs.extend([seg_label] * (len(row) - seg_start))
        while len(row) < seq_length:
            row.append(rng.choice(text_pool))
            segs.append(1)
        ids_rows.append(row)
        seg_rows.append(segs)

    return {
        "input_ids": torch.tensor(ids_rows, dtype=torch.int64),
        "image_grid_thw": torch.tensor(image_grids, dtype=torch.int64)
        if image_grids
        else None,
        "video_grid_thw": torch.tensor(video_grids, dtype=torch.int64)
        if video_grids
        else None,
        "segment_ids": torch.tensor(seg_rows, dtype=torch.int64),
        "image_token_id": image_token_id,
        "video_token_id": video_token_id,
        "spatial_merge_size": merge,
        "use_interleaved_frame_timestamp": use_interleaved,
    }


def random_rope_case(rng: random.Random) -> dict[str, Any]:
    """Build one valid randomized mRoPE case.

    Every knob varies per case: batch, seq length, placeholder ids, grid
    counts/geometry, packed segments (incl. label=0), merge size, interleaved
    flag, dtype, and None-vs-empty grids.
    """
    merge = rng.choice([1, 2, 2, 4])
    image_token_id = rng.randint(1, 50)
    video_token_id = rng.randint(1, 50)
    while video_token_id == image_token_id:
        video_token_id = rng.randint(1, 50)
    text_pool = [
        token
        for token in range(0, 80)
        if token not in (image_token_id, video_token_id)
    ]
    interleaved = rng.random() < 0.5
    batch_size = rng.randint(1, 3)
    seq_length = rng.randint(1, 96)

    image_grids: list[list[int]] = []
    video_grids: list[list[int]] = []
    ids_rows: list[list[int]] = []
    seg_rows: list[list[int]] = []
    for _ in range(batch_size):
        row: list[int] = []
        segs: list[int] = []
        while len(row) < seq_length:
            seg_label = rng.choice([0, 1, 1, 2, 3])
            seg_len = rng.randint(1, max(1, seq_length - len(row)))
            seg_start = len(row)
            # Interleave text chunks and media runs, as in real packed batches.
            while len(row) < seg_start + seg_len:
                if rng.random() < 0.45:
                    room = seg_start + seg_len - len(row)
                    row.extend(
                        rng.choice(text_pool)
                        for _ in range(rng.randint(1, min(6, room)))
                    )
                else:
                    is_image = rng.random() < 0.5
                    grids = image_grids if is_image else video_grids
                    h = merge * rng.randint(1, 4)
                    w = merge * rng.randint(1, 4)
                    room = seg_start + seg_len - len(row)
                    max_t = room // ((h // merge) * (w // merge))
                    if max_t == 0:
                        row.extend(rng.choice(text_pool) for _ in range(room))
                        continue
                    t = rng.randint(1, min(3, max_t))
                    num_tokens = t * (h // merge) * (w // merge)
                    grids.append([t, h, w])
                    token = image_token_id if is_image else video_token_id
                    row.extend(token for _ in range(num_tokens))
            segs.extend([seg_label] * (len(row) - seg_start))
        while len(row) < seq_length:
            row.append(rng.choice(text_pool))
            segs.append(1)
        ids_rows.append(row)
        seg_rows.append(segs)

    input_ids = torch.tensor(
        ids_rows, dtype=rng.choice([torch.int64, torch.int32])
    )
    segment_ids = (
        torch.tensor(seg_rows, dtype=torch.int64) if rng.random() < 0.7 else None
    )

    def build_grid(grids: list[list[int]]) -> torch.Tensor | None:
        if grids:
            return torch.tensor(grids, dtype=torch.int64)
        # Exercise both "no grid argument" and "empty grid argument".
        return None if rng.random() < 0.5 else torch.zeros((0, 3), dtype=torch.int64)

    return {
        "input_ids": input_ids,
        "image_grid_thw": build_grid(image_grids),
        "video_grid_thw": build_grid(video_grids),
        "segment_ids": segment_ids,
        "image_token_id": image_token_id,
        "video_token_id": video_token_id,
        "spatial_merge_size": merge,
        "use_interleaved_frame_timestamp": interleaved,
    }
