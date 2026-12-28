"""Checkpoint export plugin contract."""

from __future__ import annotations

from ...plugins import Plugin


class CheckpointExportPlugin(Plugin):
    """Consume completed HF exports on global rank zero.

    Other ranks wait for the callback. Finish reading before returning, since
    later saves or rotation may remove the directory. Failures are logged and
    training continues.
    """

    def on_hf_export(self, export_dir: str) -> None:
        """Consume an export whose weights and metadata have been saved."""
        raise NotImplementedError


__all__ = ["CheckpointExportPlugin"]
