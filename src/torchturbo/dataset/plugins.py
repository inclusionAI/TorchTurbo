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
    override :meth:`get_collate_fn`. Plugins that own sampling and committed
    read positions supply :meth:`get_dataloader` and the state hooks.
    """

    # Custom loaders/collators declare when labels already target the logits
    # at the same token index. This is a stream contract, not a batch field.
    labels_shifted: bool = False

    def validate_training_config(
        self, config: Any, *, micro_batch_size: int, max_length: int
    ) -> None:
        """Validate effective training settings before building the dataset."""
        return None

    def get_dataloader(self, dataset: Any) -> Any | None:
        """Return a plugin-owned loader, or ``None`` for the framework loader.

        Construction must not consume records or start producers. The engine
        restores checkpoint state before the first read. Swift loaders declare
        ``labels_shifted=True`` when labels are already aligned with logits.
        """
        return None

    def save_state(self, dataset: Any, checkpoint_dir: str, global_step: int) -> None:
        """Save committed read positions on every rank."""
        raise NotImplementedError

    def load_state(self, dataset: Any, checkpoint_dir: str) -> None:
        """Restore read positions before the first batch, without batch skipping."""
        raise NotImplementedError

    def close(self, dataset: Any) -> None:
        """Release plugin-owned workers after training, including failures."""
        return None

    def get_collate_fn(self) -> Callable[[list], dict] | None:
        """Return batch collator for a provided dataset, or ``None`` for the framework default."""
        return None

    def dataset_names(self) -> list[str]:
        raise NotImplementedError

    def dataset_info(self, name: str) -> dict[str, Any]:
        """Describe URI, columns, tags, and optional ordered ``loss_groups``."""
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
