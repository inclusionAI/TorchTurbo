"""Plugin contracts and the process-wide :class:`PluginManager`.

Plugin files register :class:`Plugin` subclasses. :class:`PluginManager`
loads bindings incrementally, runs registered load hooks for matching plugin
types, and instantiates other plugins lazily on first lookup.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, TypeVar, cast

if TYPE_CHECKING:
    from ..models.registry import TurboModelSpec
    from ..ops.plugins import OpBinding, OpPluginSpec

from ..logging import get_logger

logger = get_logger(__name__)


class Plugin:
    """Base for every ``--tt_plugin``.

    ``self.config`` holds the optional ``plugin:config`` path; the subclass
    type identifies which TorchTurbo plugin contract it implements.
    """

    plugin_name: str = ""

    def __init__(self, config: str | None = None) -> None:
        self.config: str | None = config


_PluginT = TypeVar("_PluginT", bound=Plugin)


@dataclass(frozen=True, slots=True)
class _PluginBinding:
    """One canonical ``plugin.py:config`` binding."""

    path: str
    config: str | None = None

    def display(self) -> str:
        return self.path if self.config is None else f"{self.path}:{self.config}"


class PluginManager:
    """Import plugin files and instantiate matching classes on demand.

    Use :func:`get_plugin_manager` for the process-wide manager, which supports
    incremental, idempotent :meth:`load` calls.
    """

    _instance: "PluginManager | None" = None
    _load_hooks: list[tuple[type[Plugin], Callable[[Any], None]]] = []

    def __init__(self, entries: Sequence[str] | None = None) -> None:
        self._bindings: dict[_PluginBinding, None] = {}
        self._plugins: dict[tuple[_PluginBinding, type[Plugin]], Plugin | None] = {}
        if entries:
            self.load(entries)

    @staticmethod
    def _normalize_entries(entries: Sequence[str]) -> list[_PluginBinding]:
        """Canonicalize plugin bindings and drop exact duplicates."""
        normalized: dict[_PluginBinding, None] = {}
        for entry in entries:
            raw_plugin_path, sep, raw_config = entry.partition(":")
            plugin_path = os.path.abspath(os.path.expanduser(raw_plugin_path))
            config = (
                os.path.abspath(os.path.expanduser(raw_config))
                if sep and raw_config.strip()
                else None
            )
            binding = _PluginBinding(plugin_path, config)
            if binding in normalized:
                logger.warning_rank0(
                    "Ignoring duplicate --tt_plugin binding: %s",
                    binding.display(),
                )
                continue
            normalized[binding] = None
        return list(normalized)

    @property
    def entries(self) -> list[str]:
        """Return canonical ``path:config`` bindings."""
        return [binding.display() for binding in self._bindings]

    @property
    def plugins(self) -> list[Plugin]:
        """Instantiate all configured plugins and return a snapshot in binding order."""
        return self.get_plugins(Plugin)

    @classmethod
    def register_load_hook(
        cls,
        plugin_cls: type[_PluginT],
        hook: Callable[[_PluginT], None],
    ) -> None:
        """Register ``hook`` to run once per matching plugin on load.

        If the process-wide manager already exists, ``hook`` also runs for its
        matching plugins.
        """
        entry = (plugin_cls, hook)
        if entry in cls._load_hooks:
            return
        cls._load_hooks.append(entry)
        if cls._instance is not None:
            cls._instance._run_hooks(cls._instance._plugins, [entry])

    def load(self, entries: Sequence[str]) -> None:
        """Load any new plugin bindings and run matching load hooks."""
        new_bindings = [
            b for b in self._normalize_entries(entries) if b not in self._bindings
        ]
        for binding in new_bindings:
            if not os.path.isfile(binding.path):
                raise FileNotFoundError(
                    f"--tt_plugin does not point to a file: {binding.path}"
                )
        for binding in new_bindings:
            pending = self._discover_plugins(binding)
            self._run_hooks(pending, self._load_hooks)
            self._plugins.update(pending)
            self._bindings[binding] = None

    def _discover_plugins(
        self, binding: _PluginBinding
    ) -> dict[tuple[_PluginBinding, type[Plugin]], Plugin | None]:
        module = self._import_plugin(binding.path)
        return {
            (binding, cls): None
            for cls in vars(module).values()
            if isinstance(cls, type) and issubclass(cls, Plugin) and cls.plugin_name
        }

    @staticmethod
    def _init_plugin(
        store: dict[tuple[_PluginBinding, type[Plugin]], Plugin | None],
        key: tuple[_PluginBinding, type[Plugin]],
    ) -> Plugin:
        plugin = store[key]
        if plugin is None:
            binding, cls = key
            plugin = cls(config=binding.config)
            store[key] = plugin
            logger.info_rank0(
                "Initialized plugin '%s' (%s)", cls.plugin_name, cls.__name__
            )
        return plugin

    def _run_hooks(
        self,
        store: dict[tuple[_PluginBinding, type[Plugin]], Plugin | None],
        hooks: Sequence[tuple[type[Plugin], Callable[[Any], None]]],
    ) -> None:
        for plugin_cls, hook in hooks:
            for key in store:
                if issubclass(key[1], plugin_cls):
                    hook(self._init_plugin(store, key))

    @staticmethod
    def _import_plugin(path: str):
        """Import a plugin module once, keyed by normalized path."""
        plugin_dir = os.path.dirname(path)
        if plugin_dir not in sys.path:
            sys.path.insert(0, plugin_dir)
        basename = os.path.splitext(os.path.basename(path))[0]
        path_hash = sha256(os.fsencode(path)).hexdigest()
        module_name = f"torchturbo_plugin.{basename}_{path_hash}"
        if module_name in sys.modules:
            return sys.modules[module_name]

        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load plugin module from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            if sys.modules.get(module_name) is module:
                del sys.modules[module_name]
            raise
        return module

    def get_plugins(self, plugin_cls: type[_PluginT]) -> list[_PluginT]:
        """Return matching plugins in binding order, sharing instances across queries."""
        return [
            cast(_PluginT, self._init_plugin(self._plugins, key))
            for key in self._plugins
            if issubclass(key[1], plugin_cls)
        ]


def get_plugin_manager() -> PluginManager:
    """Return the process-wide :class:`PluginManager`."""
    if PluginManager._instance is None:
        PluginManager._instance = PluginManager()
    return PluginManager._instance


def register_plugin(name: str) -> Callable:
    """Decorator naming a ``Plugin`` subclass ``name``."""
    def decorator(cls: type[Plugin]) -> type[Plugin]:
        if not issubclass(cls, Plugin):
            raise TypeError(f"{cls.__name__} must subclass Plugin")
        cls.plugin_name = name
        return cls

    return decorator


# ---------------------------------------------------------------------------
# Plugin API surface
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

    def to_spec(self) -> OpPluginSpec:
        """Build a validated :class:`OpPluginSpec` snapshot from this plugin."""
        from ..ops.plugins import OpPluginSpec

        return OpPluginSpec(type(self).plugin_name, self.get_bindings())


class ModelPlugin(Plugin):
    """Contribute model classes and metadata through the model registry."""

    def get_model_specs(self) -> list[TurboModelSpec]:
        """Return model classes and metadata for registration."""
        raise NotImplementedError


@dataclass(frozen=True)
class DatasetPrepareContext:
    """Context for DatasetPlugin"""

    encode_fn: Callable[[Mapping], dict]                         # encode function to produce input_ids
    preprocess: Callable[[Any], Any]                             # normalize datasets
    max_length: int                                              # length cap
    show_dataset: Optional[Callable[[Any, Any], Any]] = None     # auxiliary logging function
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
    "PluginManager",
    "CheckpointExportPlugin",
    "DatasetPlugin",
    "DatasetPrepareContext",
    "ModelPlugin",
    "OpPlugin",
    "get_plugin_manager",
    "register_plugin",
]
