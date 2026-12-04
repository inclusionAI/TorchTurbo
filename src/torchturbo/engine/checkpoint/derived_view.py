"""Derived checkpoint export views: rebuild instead of recursive copy.

Some input checkpoints carry subdirectories that are *derived* from the main
model weights (for Ling VL MTP: ``mtp_draft_view/``, a text-only
``BailingMoeV3ForCausalLM`` view of the same tensors used by external drafter
loading paths). A model adapter declares such directories as derived views
via its weight converter, and the saver rebuilds them after the main HF
index is published: the view's own config is kept, its weight_map is taken
from the *new* main export, referenced main shards are hardlinked (same
filesystem) or copied, and the result is validated before ``_SUCCESS`` may
be written. Any failure raises -- a save that cannot produce a consistent
view must fail loudly instead of exporting a stale one.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

HF_INDEX_FILE = "model.safetensors.index.json"

# Companion files a standalone drafter load needs next to config.json.
_VIEW_COMPANION_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
)


_DTYPE_ITEMSIZE = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}


def _shard_param_sizes(shard_path: Path) -> dict[str, int]:
    """Param -> byte size from a safetensors header (no tensor data read)."""
    sizes: dict[str, int] = {}
    with safe_open(str(shard_path), framework="pt") as f:
        for key in f.keys():
            tensor_slice = f.get_slice(key)
            shape, dtype = tensor_slice.get_shape(), tensor_slice.get_dtype()
            itemsize = _DTYPE_ITEMSIZE[str(dtype)]
            numel = 1
            for dim in shape:
                numel *= dim
            sizes[key] = numel * itemsize
    return sizes


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        size_gb = src.stat().st_size / (1024 ** 3)
        logger.warning(
            "[save] hardlink across filesystems unsupported for %s; "
            "falling back to a full copy of %.2f GiB",
            src.name, size_gb,
        )
        shutil.copy2(src, dst)


def _validate_view_params(
    view_dir: Path,
    main_dir: Path,
    sample_params: list[str],
) -> None:
    """Compare sample params loaded through each side's own index.

    Tensors are compared with torch.equal: BF16 checkpoints cannot round-trip
    through numpy (unsupported ScalarType BFloat16).
    """
    def _load(param: str, root: Path):
        weight_map, _ = _load_index(root)
        shard = root / weight_map[param]
        with safe_open(str(shard), framework="pt") as f:
            return f.get_tensor(param)

    for param in sample_params:
        view_tensor = _load(param, view_dir)
        main_tensor = _load(param, main_dir)
        if not torch.equal(view_tensor, main_tensor):
            raise RuntimeError(
                f"derived view param {param!r} does not match the main export"
            )


def _load_index(root: Path) -> tuple[dict[str, str], dict[str, Any]]:
    with open(root / HF_INDEX_FILE) as f:
        index = json.load(f)
    return index.get("weight_map", {}), index.get("metadata", {})


def rebuild_derived_views(
    src_path: str | Path,
    save_path: str | Path,
    final_weight_map: dict[str, str],
    sample_params: list[str] | None = None,
    required_params: list[str] | None = None,
    dirnames: Sequence[str] = (),
) -> list[str]:
    """Rebuild every derived view present in the source export.

    Called after the main HF index is published and before the outer
    ``_SUCCESS`` marker. Returns the list of rebuilt view dirnames. Raises on
    any failure so the save cannot publish a stale or half-written view.
    required_params: weights that must exist in the export (e.g. the expected
    MTP layer params derived from the model config); a missing one fails the
    save rather than exporting a silently incomplete view.
    dirnames: derived view directory names declared by the caller's weight
    converter.
    """
    if required_params:
        missing = [p for p in required_params if p not in final_weight_map]
        if missing:
            raise RuntimeError(
                f"export is missing required weights (e.g. MTP layers): {missing}"
            )
    src_path = Path(src_path)
    save_path = Path(save_path)
    rebuilt: list[str] = []
    for dirname in dirnames:
        src_view = src_path / dirname
        if not src_view.is_dir():
            continue
        out_view = save_path / dirname
        weight_map = dict(final_weight_map)

        tmp_view = save_path / f".{dirname}.rebuild_tmp"
        if tmp_view.exists():
            shutil.rmtree(tmp_view)
        tmp_view.mkdir(parents=True)
        try:
            # 1. hardlink (or copy) the referenced main shards.
            for shard_name in sorted(set(weight_map.values())):
                _link_or_copy(save_path / shard_name, tmp_view / shard_name)
            # 2. keep the view's own config (text-model config of the drafter)
            #    plus the companion files a standalone drafter load needs.
            src_config = src_view / "config.json"
            if not src_config.exists():
                raise RuntimeError(
                    f"derived view source is missing its config: {src_config}"
                )
            shutil.copy2(src_config, tmp_view / "config.json")
            for companion in _VIEW_COMPANION_FILES:
                src_companion = src_view / companion
                if src_companion.exists():
                    shutil.copy2(src_companion, tmp_view / companion)
            # 3. total_size from shard headers of the linked shards. Every
            #    mapped param must exist in the header of the shard its
            #    weight_map entry points to: a param missing there would
            #    otherwise be silently counted as 0 bytes and produce an
            #    index pointing at a nonexistent tensor.
            per_shard_sizes: dict[str, dict[str, int]] = {}
            for shard_name in sorted(set(weight_map.values())):
                per_shard_sizes[shard_name] = _shard_param_sizes(tmp_view / shard_name)
            absent = [
                param
                for param, shard_name in weight_map.items()
                if param not in per_shard_sizes[shard_name]
            ]
            if absent:
                raise RuntimeError(
                    "derived view weight_map references params absent from the "
                    f"mapped shard headers: {absent}"
                )
            total_size = sum(
                per_shard_sizes[shard_name][param]
                for param, shard_name in weight_map.items()
            )
            index = {
                "metadata": {"total_size": total_size},
                "weight_map": weight_map,
            }
            with open(tmp_view / HF_INDEX_FILE, "w") as f:
                json.dump(index, f, indent=2)
            # 4. validate sample params byte-equal through each side's index.
            if sample_params:
                _validate_view_params(tmp_view, save_path, sample_params)
            # 5. atomic-ish publish.
            if out_view.exists():
                shutil.rmtree(out_view)
            os.rename(tmp_view, out_view)
        except Exception:
            shutil.rmtree(tmp_view, ignore_errors=True)
            raise
        rebuilt.append(dirname)
        logger.info(
            "[save] rebuilt derived view %s: %d params across %d linked shards",
            dirname, len(weight_map), len(set(weight_map.values())),
        )
    return rebuilt
