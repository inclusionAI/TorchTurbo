"""Unit tests for the derived-view rebuild (checkpoint/derived_view.py)."""
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from torchturbo.engine.checkpoint.derived_view import rebuild_derived_views


def _write_main_export(root: Path, weights: dict[str, torch.Tensor]) -> None:
    save_file(weights, str(root / "model-00001-of-00001.safetensors"))
    index = {
        "metadata": {"total_size": 0},
        "weight_map": {name: "model-00001-of-00001.safetensors" for name in weights},
    }
    (root / "model.safetensors.index.json").write_text(json.dumps(index))


def _write_src_view(root: Path, dirname: str) -> None:
    view = root / dirname
    view.mkdir(parents=True)
    (view / "config.json").write_text("{}")


def test_rebuild_links_shards_and_validates(tmp_path):
    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()
    out.mkdir()
    _write_src_view(src, "mtp_draft_view")
    weights = {"a.weight": torch.ones(4)}
    _write_main_export(out, weights)

    rebuilt = rebuild_derived_views(
        src, out, {"a.weight": "model-00001-of-00001.safetensors"},
        sample_params=["a.weight"], required_params=["a.weight"],
        dirnames=["mtp_draft_view"],
    )
    assert rebuilt == ["mtp_draft_view"]
    view = out / "mtp_draft_view"
    assert (view / "config.json").exists()
    index = json.loads((view / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {"a.weight": "model-00001-of-00001.safetensors"}


def test_missing_required_param_fails_loud(tmp_path):
    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()
    out.mkdir()
    _write_src_view(src, "mtp_draft_view")
    _write_main_export(out, {"a.weight": torch.ones(4)})

    with pytest.raises(RuntimeError, match="missing required weights"):
        rebuild_derived_views(
            src, out, {"a.weight": "model-00001-of-00001.safetensors"},
            required_params=["missing.weight"], dirnames=["mtp_draft_view"],
        )


def test_absent_view_dir_is_skipped(tmp_path):
    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()
    out.mkdir()
    _write_main_export(out, {"a.weight": torch.ones(4)})

    rebuilt = rebuild_derived_views(
        src, out, {"a.weight": "model-00001-of-00001.safetensors"},
        dirnames=["mtp_draft_view"],
    )
    assert rebuilt == []


def test_absent_param_in_shard_header_fails_loud(tmp_path):
    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()
    out.mkdir()
    _write_src_view(src, "mtp_draft_view")
    _write_main_export(out, {"a.weight": torch.ones(4)})

    with pytest.raises(RuntimeError, match="absent from the"):
        rebuild_derived_views(
            src, out, {"ghost.weight": "model-00001-of-00001.safetensors"},
            dirnames=["mtp_draft_view"],
        )
