"""Plugin system: ``--tt_plugin`` files register ``Plugin`` subclasses; ``PluginManager``
loads them and hands each to the ``PluginConsumer`` that recognizes it.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

if TYPE_CHECKING:
    from ..ops.plugins import OpBinding

from ..logging import get_logger

logger = get_logger(__name__)


class Plugin:
    """Base for every ``--tt_plugin``; ``self.config`` is the bound ``plugin:config``.
    A plugin's contract is its base class (e.g. :class:`DatasetPlugin`); consumers
    match plugins by ``isinstance``."""

    def __init__(self, config: str | None = None) -> None:
        self.config: str | None = config


class PluginConsumer:
    """A component that uses plugins: ``matches`` recognizes the plugins it consumes,
    ``consume`` puts a recognized plugin to use."""

    def matches(self, plugin: Plugin) -> bool:
        raise NotImplementedError

    def consume(self, plugin: Plugin) -> None:
        raise NotImplementedError


class PluginManager:
    """Loads ``--tt_plugin`` files and hands each loaded plugin to a :class:`PluginConsumer`."""

    def __init__(self, paths: list[str] | None = None) -> None:
        self.plugins: list[Plugin] = []
        self.load(paths or [])

    def load(self, paths: list[str]) -> None:
        """Import each plugin file and instantiate its registered plugin classes (deduped by class)."""
        for entry in paths:
            plugin_path, sep, config = entry.partition(":")
            plugin_path = os.path.abspath(os.path.expanduser(plugin_path))
            if not os.path.isfile(plugin_path):
                raise FileNotFoundError(f"--tt_plugin does not point to a file: {plugin_path}")
            bound = os.path.abspath(os.path.expanduser(config)) if sep and config.strip() else None
            module = self._import_plugin(plugin_path)

            for cls in vars(module).values():
                if not (isinstance(cls, type) and issubclass(cls, Plugin) and getattr(cls, "plugin_name", None)):
                    continue
                if any(type(x) is cls for x in self.plugins):
                    continue
                self.plugins.append(cls(config=bound))
                logger.info_rank0(
                    "Initialized plugin '%s' (%s)",
                    cls.plugin_name, cls.__name__,
                )

    def try_consume(self, consumer: PluginConsumer, *, strict: bool = False) -> None:
        """Consume matching plugins; strict mode propagates errors, otherwise logs and skips."""
        for plugin in self.plugins:
            if not consumer.matches(plugin):
                continue
            try:
                consumer.consume(plugin)
            except Exception:
                if strict:
                    raise
                logger.warning_rank0(
                    "Plugin consumer %s failed on plugin '%s' (%s); skipping.",
                    type(consumer).__name__,
                    getattr(plugin, "plugin_name", "?"),
                    type(plugin).__name__,
                    exc_info=True,
                )

    @staticmethod
    def _import_plugin(path: str):
        """Import (once) the plugin .py at ``path`` and return its module object."""
        plugin_dir = os.path.dirname(path)
        if plugin_dir not in sys.path:
            sys.path.insert(0, plugin_dir)
        module_name = f"torchturbo_plugin.{os.path.splitext(os.path.basename(path))[0]}"
        if module_name in sys.modules:
            return sys.modules[module_name]
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load plugin module from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module


def register_plugin(name: str) -> Callable:
    """Decorator naming a ``Plugin`` subclass ``name``."""
    def decorator(cls: type[Plugin]) -> type[Plugin]:
        if not issubclass(cls, Plugin):
            raise TypeError(f"{cls.__name__} must subclass Plugin")
        cls.plugin_name = name
        return cls

    return decorator


# ---------------------------------------------------------------------------
# Plugin API surface (consumers down-cast by plugin base class)
# ---------------------------------------------------------------------------


class CheckpointExportPlugin(Plugin):
    """Consume completed HF exports on global rank zero.

    Other ranks wait for the callback. Finish reading before returning, since
    later saves or rotation may remove the directory. Failures are logged and
    training continues.
    """

    def on_hf_export(self, export_dir: str) -> None:
        """Consume an export whose weights and metadata have been saved."""
        raise NotImplementedError


class OpPlugin(Plugin):
    """Supply external operator bindings through the shared plugin lifecycle."""

    def get_bindings(self) -> list[OpBinding]:
        """Return bindings without importing or initializing device kernels."""
        raise NotImplementedError


@dataclass(frozen=True)
class DatasetPrepareContext:
    """Context for DatasetPlugin"""

    encode_fn: Callable[[Mapping], dict]                         # encode function to produce input_ids
    preprocess: Callable[[Any], Any]                             # normalize datasets
    max_length: int                                              # length cap
    show_dataset: Optional[Callable[[Any, Any], Any]] = None     # auxiluary logging function
    cache_path: Optional[str] = None                             # cache dir
    num_proc: int = 1                                            # parallel encode workers
    seed: int = 42


class DatasetPlugin(Plugin):
    """Supply raw rows, finite datasets, or plugin-owned training streams.

    Finite provided datasets are pack-grouped (default collator) or one packed
    row per item; the latter override :meth:`get_collate_fn`. Plugins that own
    sampling and committed read positions supply :meth:`get_dataloader` and
    the corresponding state hooks.
    """

    def validate_training_config(
        self, config: Any, *, micro_batch_size: int, max_length: int
    ) -> None:
        """Check data settings against effective training settings before building.

        Plugins without training-specific data constraints keep the default no-op.
        """
        return None

    def get_dataloader(self, dataset: Any) -> Any | None:
        """Return a plugin-owned loader, or None to keep the framework loader.

        A custom loader yields trainer-ready batches and owns sampling and
        packing. Construction must not consume records or start producers:
        checkpoint state is restored before the first read. Override save_state
        and load_state for this path; close releases any owned workers.
        """
        return None

    def save_state(self, dataset: Any, checkpoint_dir: str, global_step: int) -> None:
        """Save committed read positions on all ranks after a trainer checkpoint."""
        raise NotImplementedError

    def load_state(self, dataset: Any, checkpoint_dir: str) -> None:
        """Restore read positions before the first batch, without batch skipping."""
        raise NotImplementedError

    def close(self, dataset: Any) -> None:
        """Release plugin-owned workers after training, including failures."""
        return None

    def get_collate_fn(self) -> Callable[[list], dict] | None:
        """Batch collator for the provided dataset; ``None`` keeps the framework
        collator. Override for one-packed-row-per-item plugins."""
        return None

    def dataset_names(self) -> list[str]:
        raise NotImplementedError

    def dataset_info(self, name: str) -> dict[str, Any]:
        """Describe the dataset's URI, columns, tags and optional loss groups.

        Mixed datasets opt in with an ordered ``loss_groups`` tuple of active
        sources. All ranks must use the same tuple, and each batch identifies
        its group with ``dataset_name``. Fewer than two sources keep ordinary
        loss reporting.
        """
        raise NotImplementedError

    def provides_dataset(self, name: str) -> bool:
        """Whether this plugin provides the complete dataset itself; default False."""
        return False

    def build_dataset(self, name: str, ctx: DatasetPrepareContext) -> tuple[Any, Any]:
        """Return ``(train_dataset, val_dataset)``; only called when ``provides_dataset`` is True."""
        raise NotImplementedError

    def samples(self, name: str, cache_dir: str | None = None) -> Any:
        """Return raw rows (HF Dataset); only used when ``provides_dataset`` is False."""
        raise NotImplementedError


__all__ = [
    "Plugin",
    "PluginConsumer",
    "PluginManager",
    "CheckpointExportPlugin",
    "DatasetPlugin",
    "DatasetPrepareContext",
    "OpPlugin",
    "register_plugin",
]
