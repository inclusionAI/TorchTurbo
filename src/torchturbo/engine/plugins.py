"""Plugin contracts and the process-wide :class:`PluginManager`.

Plugin files register subclasses. Callers request instances by base class
and handle registration and errors in their own modules.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, TypeVar, cast

if TYPE_CHECKING:
    from ..models.registry import TurboModelSpec
    from ..ops.plugins import OpBinding

from ..logging import get_logger

logger = get_logger(__name__)


class Plugin:
    """Base for every ``--tt_plugin``; ``self.config`` is the bound ``plugin:config``.
    The plugin base class identifies the interface it implements.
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
    """Import plugin files at startup and instantiate matching classes on demand.

    Use get_or_create for process-wide bindings. Direct construction makes an
    independent manager for standalone callers.
    """

    _instance: "PluginManager | None" = None

    def __init__(self, entries: list[str] | None = None) -> None:
        self._bindings = self._normalize_entries(entries or [])
        self._plugins: dict[tuple[_PluginBinding, type[Plugin]], Plugin | None] = {}
        for binding in self._bindings:
            if not os.path.isfile(binding.path):
                raise FileNotFoundError(
                    f"--tt_plugin does not point to a file: {binding.path}"
                )
        for binding in self._bindings:
            self._discover_plugins(binding)

    @staticmethod
    def _normalize_entries(entries: list[str]) -> list[_PluginBinding]:
        """Canonicalize plugin bindings and drop exact duplicates."""
        normalized: list[_PluginBinding] = []
        seen: set[_PluginBinding] = set()

        for entry in entries:
            raw_plugin_path, sep, raw_config = entry.partition(":")
            plugin_path = os.path.abspath(os.path.expanduser(raw_plugin_path))
            config = (
                os.path.abspath(os.path.expanduser(raw_config))
                if sep and raw_config.strip()
                else None
            )
            binding = _PluginBinding(plugin_path, config)
            if binding in seen:
                logger.warning_rank0(
                    "Ignoring duplicate --tt_plugin binding: %s:%s",
                    binding.path,
                    binding.config,
                )
                continue
            normalized.append(binding)
            seen.add(binding)
        return normalized

    @property
    def entries(self) -> list[str]:
        """Return canonical ``path:config`` bindings."""
        return [binding.display() for binding in self._bindings]

    @property
    def plugins(self) -> list[Plugin]:
        """Instantiate all configured plugins and return a snapshot in binding order."""
        return self.get_plugins(Plugin)

    @classmethod
    def get_or_create(cls, entries: list[str] | None = None) -> "PluginManager":
        """Return the process manager, creating it on first use.

        The first call fixes the bindings. Later calls may omit entries or
        supply the same normalized bindings.
        """
        if cls._instance is None:
            cls._instance = cls(entries)
        elif entries is not None:
            requested = cls._normalize_entries(entries)
            if requested != cls._instance._bindings:
                raise ValueError(
                    "PluginManager is already configured for this process. Requested "
                    f"plugin bindings differ: current={cls._instance.entries!r}, "
                    f"requested={[binding.display() for binding in requested]!r}."
                )
        return cls._instance

    def _discover_plugins(self, binding: _PluginBinding) -> None:
        module = self._import_plugin(binding.path)
        for cls in vars(module).values():
            if isinstance(cls, type) and issubclass(cls, Plugin) and cls.plugin_name:
                self._plugins[binding, cls] = None

    @staticmethod
    def _import_plugin(path: str):
        """Cache each plugin by its normalized path, independent of load order."""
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
        matches: list[_PluginT] = []
        for key, plugin in self._plugins.items():
            binding, cls = key
            if not issubclass(cls, plugin_cls):
                continue
            if plugin is None:
                plugin = cls(config=binding.config)
                self._plugins[key] = plugin
                logger.info_rank0("Initialized plugin '%s' (%s)", cls.plugin_name, cls.__name__)
            matches.append(cast(_PluginT, plugin))
        return matches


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
    "PluginManager",
    "CheckpointExportPlugin",
    "DatasetPlugin",
    "DatasetPrepareContext",
    "ModelPlugin",
    "OpPlugin",
    "register_plugin",
]
