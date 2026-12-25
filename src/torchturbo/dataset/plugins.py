"""Dataset plugin contract and preparation context."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..plugins import Plugin


@dataclass(frozen=True)
class DatasetPrepareContext:
    """Context passed to :meth:`DatasetPlugin.build_dataset`."""

    encode_fn: Callable[[Mapping], dict]
    preprocess: Callable[[Any], Any]
    max_length: int
    show_dataset: Callable[[Any, Any], Any] | None = None
    cache_path: str | None = None
    num_proc: int = 1
    seed: int = 42


class DatasetPlugin(Plugin):
    """Supply a training dataset per name.

    A plugin either builds the complete dataset (``provides_dataset(name)`` is
    ``True``) or supplies raw rows via :meth:`samples`. Provided datasets are
    pack-grouped (default collator) or one packed row per item; the latter
    override :meth:`get_collate_fn`.
    """

    def get_collate_fn(self) -> Callable[[list], dict] | None:
        """Return batch collator for a provided dataset, or ``None`` for the framework default."""
        return None

    def dataset_names(self) -> list[str]:
        raise NotImplementedError

    def dataset_info(self, name: str) -> dict[str, Any]:
        raise NotImplementedError

    def provides_dataset(self, name: str) -> bool:
        """Whether this plugin builds the complete dataset itself; default False."""
        return False

    def build_dataset(self, name: str, ctx: DatasetPrepareContext) -> tuple[Any, Any]:
        """Return ``(train_dataset, val_dataset)``; only called when ``provides_dataset`` is True."""
        raise NotImplementedError

    def samples(self, name: str, cache_dir: str | None = None) -> Any:
        """Return raw rows (HF Dataset); only used when ``provides_dataset`` is False."""
        raise NotImplementedError


__all__ = [
    "DatasetPlugin",
    "DatasetPrepareContext",
]
