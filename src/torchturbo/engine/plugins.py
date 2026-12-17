"""Plugin contracts and the process-wide :class:`PluginManager`.

``--tt_plugin`` files register ``Plugin`` subclasses.  ``PluginManager`` imports
each plugin once and dispatches the instances to caller-created ``PluginConsumer``
objects.  It does not import any model, operator, dataset, or checkpoint code.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

if TYPE_CHECKING:
    from ..models.registry import TurboModelSpec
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


@dataclass(frozen=True, slots=True)
class _PluginBinding:
    """One canonical ``plugin.py:config`` binding."""

    path: str
    config: str | None = None

    def display(self) -> str:
        return self.path if self.config is None else f"{self.path}:{self.config}"


class PluginManager:
    """Load plugin files once and dispatch them to calling-side consumers.

    The manager knows nothing about models, operators, datasets, or checkpoints.
    Consumers are constructed by the module that owns a plugin contract and call
    :meth:`consume`; no consumer is imported here.
    """

    _instance: "PluginManager | None" = None

    def __init__(self, entries: list[str] | None = None) -> None:
        self._bindings: list[_PluginBinding] = []
        self._plugins: list[Plugin] = []
        self._consumed_once: bool = False
        self.load(entries or [])

    @staticmethod
    def _normalize_entries(entries: list[str]) -> list[_PluginBinding]:
        """Canonicalize plugin bindings and drop exact duplicates."""
        normalized: list[_PluginBinding] = []
        seen: set[tuple[str, str | None]] = set()

        for entry in entries:
            raw_plugin_path, sep, raw_config = entry.partition(":")
            plugin_path = os.path.abspath(os.path.expanduser(raw_plugin_path))
            config = (
                os.path.abspath(os.path.expanduser(raw_config))
                if sep and raw_config.strip()
                else None
            )
            binding = _PluginBinding(plugin_path, config)
            key = (binding.path, binding.config)
            if key in seen:
                logger.warning_rank0(
                    "Ignoring duplicate --tt_plugin binding: %s:%s",
                    binding.path,
                    binding.config,
                )
                continue
            normalized.append(binding)
            seen.add(key)
        return normalized

    @property
    def entries(self) -> list[str]:
        """Return canonical ``path:config`` bindings."""
        return [binding.display() for binding in self._bindings]

    @property
    def plugins(self) -> list[Plugin]:
        """Return loaded plugin instances as a read-only snapshot."""
        return list(self._plugins)

    @classmethod
    def get_or_create(cls, entries: list[str] | None = None) -> "PluginManager":
        """Return the process manager, creating it on first use.

        Passing a non-``None`` binding rebinds the existing manager. ``None``
        returns the existing manager without changing its binding.
        """
        if cls._instance is None:
            cls._instance = cls(entries)
        elif entries is not None:
            cls._instance.load(entries)
        return cls._instance

    @classmethod
    def clear(cls) -> None:
        """Drop the process-wide manager.

        Consumers are owned by their callers, so consumers are responsible for
        undoing any state they created.  The manager only forgets the loaded
        plugin set.
        """
        cls._instance = None

    def load(self, entries: list[str]) -> None:
        """Replace the binding set before any consumer observed the plugins."""
        requested = self._normalize_entries(entries or [])
        if requested == self._bindings:
            return

        if self._consumed_once:
            raise ValueError(
                "PluginManager is already configured for this process. Requested "
                f"plugin bindings differ: current={self.entries!r}, "
                f"requested={[binding.display() for binding in requested]!r}."
            )
        missing = [
            binding.path
            for binding in requested
            if not os.path.isfile(binding.path)
        ]
        if missing:
            raise FileNotFoundError(
                f"--tt_plugin does not point to a file: {missing[0]}"
            )
        if self._bindings:
            self._plugins.clear()

        self._bindings = requested
        for binding in requested:
            self._load_binding(binding)

    def _load_binding(self, binding: _PluginBinding) -> None:
        module = self._import_plugin(binding.path)
        for cls in vars(module).values():
            if not (
                isinstance(cls, type)
                and issubclass(cls, Plugin)
                and getattr(cls, "plugin_name", None)
            ):
                continue
            if any(type(plugin) is cls for plugin in self._plugins):
                continue
            self._plugins.append(cls(config=binding.config))
            logger.info_rank0(
                "Initialized plugin '%s' (%s)",
                cls.plugin_name,
                cls.__name__,
            )

    @staticmethod
    def _import_plugin(path: str):
        """Import each plugin file once and disambiguate duplicate basenames."""
        plugin_dir = os.path.dirname(path)
        if plugin_dir not in sys.path:
            sys.path.insert(0, plugin_dir)
        basename = os.path.splitext(os.path.basename(path))[0]
        module_name = f"torchturbo_plugin.{basename}"
        if (
            module_name in sys.modules
            and getattr(sys.modules[module_name], "__file__", None) != path
        ):
            # Multiple model directories commonly provide a ``plugin.py``.
            module_name = (
                f"torchturbo_plugin.{sha256(path.encode()).hexdigest()[:8]}.{basename}"
            )
        if module_name in sys.modules:
            return sys.modules[module_name]

        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load plugin module from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    def consume(self, consumer: PluginConsumer, *, strict: bool = False) -> None:
        """Dispatch matching plugins to ``consumer``.

        The manager does not keep a reference to the consumer; lifecycle stays
        with the caller that created it.
        """
        self._consumed_once = True
        for plugin in self._plugins:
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


class ModelPlugin(Plugin):
    """Contribute model metadata without eagerly importing model implementations."""

    def get_model_specs(self) -> list[TurboModelSpec]:
        """Return deferred model descriptors used by framework adapters and the engine."""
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
    """Supplies a training dataset per name: build the complete dataset, or supply
    raw rows. Provided datasets are pack-grouped (default collator) or one packed
    row per item; the latter override :meth:`get_collate_fn`."""

    def get_collate_fn(self) -> Callable[[list], dict] | None:
        """Batch collator for the provided dataset; ``None`` keeps the framework
        collator. Override for one-packed-row-per-item plugins."""
        return None

    def dataset_names(self) -> list[str]:
        raise NotImplementedError

    def dataset_info(self, name: str) -> dict[str, Any]:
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
    "ModelPlugin",
    "OpPlugin",
    "register_plugin",
]
