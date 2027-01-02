"""Plugin system tests; ``torchturbo.plugins`` loaded with a stubbed logger (no torch)."""

from __future__ import annotations

import importlib.util
import os
import sys
import types

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC_ROOT = os.path.join(_REPO_ROOT, "src", "torchturbo")


def _load_module(monkeypatch, name: str, rel_path: str):
    path = os.path.join(_SRC_ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def module(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    before = set(sys.modules)
    tt = types.ModuleType("torchturbo")
    tt.__path__ = [_SRC_ROOT]
    logging_mod = types.ModuleType("torchturbo.logging")

    class _StubLogger:
        def info(self, *a, **k):
            pass

        def info_rank0(self, *a, **k):
            pass

        def warning(self, *a, **k):
            pass

        def warning_rank0(self, *a, **k):
            pass

    logging_mod.get_logger = lambda *a, **k: _StubLogger()
    monkeypatch.setitem(sys.modules, "torchturbo", tt)
    monkeypatch.setitem(sys.modules, "torchturbo.logging", logging_mod)

    dataset_pkg = types.ModuleType("torchturbo.dataset")
    dataset_pkg.__path__ = [os.path.join(_SRC_ROOT, "dataset")]
    engine_pkg = types.ModuleType("torchturbo.engine")
    engine_pkg.__path__ = [os.path.join(_SRC_ROOT, "engine")]
    ckpt_pkg = types.ModuleType("torchturbo.engine.checkpoint")
    ckpt_pkg.__path__ = [os.path.join(_SRC_ROOT, "engine", "checkpoint")]
    monkeypatch.setitem(sys.modules, "torchturbo.dataset", dataset_pkg)
    monkeypatch.setitem(sys.modules, "torchturbo.engine", engine_pkg)
    monkeypatch.setitem(sys.modules, "torchturbo.engine.checkpoint", ckpt_pkg)

    plugins_mod = _load_module(monkeypatch, "torchturbo.plugins", "plugins.py")
    dataset_plugins = _load_module(
        monkeypatch, "torchturbo.dataset.plugins", os.path.join("dataset", "plugins.py")
    )
    ckpt_plugins = _load_module(
        monkeypatch,
        "torchturbo.engine.checkpoint.plugins",
        os.path.join("engine", "checkpoint", "plugins.py"),
    )
    plugins_mod.DatasetPlugin = dataset_plugins.DatasetPlugin
    plugins_mod.CheckpointExportPlugin = ckpt_plugins.CheckpointExportPlugin

    yield plugins_mod
    for name in set(sys.modules) - before:
        if name.startswith("torchturbo_plugin."):
            del sys.modules[name]


_counter = 0


def _write_plugin(tmp_path, body: str, name: str | None = None) -> str:
    global _counter
    _counter += 1
    name = name or f"plug_{_counter}.py"
    path = tmp_path / name
    path.write_text(body)
    return str(path)


def test_register_plugin_rejects_non_plugin_subclass(module, tmp_path):
    plugin_file = _write_plugin(
        tmp_path,
        "from torchturbo.plugins import Plugin, register_plugin\n"
        "@register_plugin('bad')\nclass Bad:\n"
        "    pass\n",
    )
    with pytest.raises(TypeError):
        module.PluginManager([plugin_file])


def test_load_populates_dataset_plugin(module, tmp_path):
    plugin_file = _write_plugin(
        tmp_path,
        "from torchturbo.dataset.plugins import DatasetPlugin\n"
        "from torchturbo.plugins import register_plugin\n"
        "@register_plugin('ds')\nclass Ds(DatasetPlugin):\n"
        "    def __init__(self, config=None):\n"
        "        super().__init__(config)\n"
        "        self.names_ = ['a', 'b']\n"
        "    def dataset_names(self): return list(self.names_)\n"
        "    def dataset_info(self, name): return {}\n",
    )
    manager = module.PluginManager([plugin_file])
    assert len(manager.plugins) == 1
    assert isinstance(manager.plugins[0], module.DatasetPlugin)
    assert manager.plugins[0].dataset_names() == ["a", "b"]
    assert manager.plugins[0].dataset_info("a") == {}


def test_plugin_config_binding_passed_to_init(module, tmp_path):
    plugin_file = _write_plugin(
        tmp_path,
        "from torchturbo.dataset.plugins import DatasetPlugin\n"
        "from torchturbo.plugins import register_plugin\n"
        "RAN=[]\n"
        "@register_plugin('ds')\nclass Ds(DatasetPlugin):\n"
        "    def __init__(self, config=None):\n"
        "        super().__init__(config)\n"
        "        RAN.append(self.config)\n",
    )
    cfg = tmp_path / "datasets.json"
    cfg.write_text("{}")
    manager = module.PluginManager([f"{plugin_file}:{cfg}"])
    assert manager.plugins[0].config == str(cfg)


def test_load_only_does_not_register_modules_without_decorator(module, tmp_path):
    plugin_file = _write_plugin(tmp_path, "MARKER = 'loaded'\n")
    manager = module.PluginManager([plugin_file])
    assert manager.plugins == []
    loaded = next(
        mod for name, mod in sys.modules.items()
        if name.startswith("torchturbo_plugin.") and mod.__file__ == plugin_file
    )
    assert loaded.MARKER == "loaded"


def test_missing_file_raises(module, tmp_path):
    with pytest.raises(FileNotFoundError):
        module.PluginManager([str(tmp_path / "nope.py")])


def test_same_plugin_basename_in_different_directories_is_distinct(module, tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()

    first = _write_plugin(
        first_dir,
        "from torchturbo.plugins import Plugin, register_plugin\n"
        "@register_plugin('first')\n"
        "class First(Plugin):\n"
        "    marker = 'first'\n",
        name="plugin.py",
    )
    second = _write_plugin(
        second_dir,
        "from torchturbo.plugins import Plugin, register_plugin\n"
        "@register_plugin('second')\n"
        "class Second(Plugin):\n"
        "    marker = 'second'\n",
        name="plugin.py",
    )

    manager = module.PluginManager([first, second])
    names = {plugin.marker: type(plugin).__module__ for plugin in manager.plugins}
    assert set(names) == {"first", "second"}
    assert names["first"] != names["second"]
    first_module = sys.modules[names["first"]]
    assert module.PluginManager._import_plugin(first) is first_module
    for name in names.values():
        del sys.modules[name]

    reversed_manager = module.PluginManager([second, first])
    assert {p.marker: type(p).__module__ for p in reversed_manager.plugins} == names


def test_class_aliases_load_once_per_binding(module, tmp_path):
    path = _write_plugin(
        tmp_path,
        "from torchturbo.plugins import Plugin, register_plugin\n"
        "@register_plugin('named')\n"
        "class Named(Plugin): pass\n"
        "Alias = Named\n",
    )
    manager = module.PluginManager([f"{path}:a.yaml", f"{path}:b.yaml"])
    assert [p.config for p in manager.plugins] == [
        os.path.abspath("a.yaml"), os.path.abspath("b.yaml")
    ]


def test_failed_import_does_not_cache_partial_module(module, tmp_path):
    path = _write_plugin(tmp_path, "raise RuntimeError('incomplete')\n")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="incomplete"):
            module.PluginManager([path])


def test_duplicate_path_binding_is_loaded_once(module, tmp_path):
    plugin_file = _write_plugin(
        tmp_path,
        "from torchturbo.plugins import Plugin, register_plugin\n"
        "@register_plugin('ds')\n"
        "class Ds(Plugin):\n"
        "    pass\n",
    )
    config = tmp_path / "config.yaml"
    config.write_text("plugin: config")

    binding = f"{plugin_file}:{config}"
    manager = module.PluginManager([binding, binding])
    assert manager.plugins
    assert len(manager.plugins) == 1
    assert manager.entries == [f"{plugin_file}:{config}"]


def test_get_plugins_filters_by_base_class(module, tmp_path):
    plugin_file = _write_plugin(
        tmp_path,
        "from torchturbo.dataset.plugins import DatasetPlugin\n"
        "from torchturbo.plugins import register_plugin\n"
        "@register_plugin('ds')\nclass Ds(DatasetPlugin):\n"
        "    def dataset_names(self): return ['a']\n"
        "    def dataset_info(self, name): return {}\n",
    )
    manager = module.PluginManager([plugin_file])

    datasets = manager.get_plugins(module.DatasetPlugin)
    assert [plugin.dataset_names() for plugin in datasets] == [["a"]]
    assert manager.get_plugins(module.CheckpointExportPlugin) == []
    assert manager.get_plugins(module.Plugin) == datasets


def test_lazy_instances_are_shared_across_types_and_isolated_by_binding(module, tmp_path):
    class UnrelatedPlugin(module.Plugin):
        pass

    path = _write_plugin(tmp_path, """
from torchturbo.dataset.plugins import DatasetPlugin
from torchturbo.engine.checkpoint.plugins import CheckpointExportPlugin
from torchturbo.plugins import register_plugin

@register_plugin("both")
class Both(DatasetPlugin, CheckpointExportPlugin):
    calls = []

    def __init__(self, config):
        super().__init__(config)
        self.calls.append(config)

Alias = Both
""")
    configs = [str(tmp_path / name) for name in ("first.yaml", "second.yaml")]
    manager = module.PluginManager([f"{path}:{config}" for config in configs])
    cls = manager._import_plugin(path).Both
    assert manager.get_plugins(UnrelatedPlugin) == []
    assert cls.calls == []

    first, second = manager.get_plugins(module.CheckpointExportPlugin)
    assert first is not second
    assert [first.config, second.config] == configs
    assert manager.get_plugins(module.DatasetPlugin) == [first, second]
    assert manager.get_plugins(cls) == [first, second]
    assert manager.plugins == [first, second]
    assert cls.calls == configs


def test_checkpoint_export_plugin_loads_without_platform_sdk(module, tmp_path):
    plugin_file = _write_plugin(
        tmp_path,
        "from torchturbo.engine.checkpoint.plugins import CheckpointExportPlugin\n"
        "from torchturbo.plugins import register_plugin\n"
        "@register_plugin('export')\n"
        "class Export(CheckpointExportPlugin):\n"
        "    def on_hf_export(self, export_dir):\n"
        "        self.export_dir = export_dir\n",
    )
    manager = module.PluginManager([plugin_file])
    assert len(manager.plugins) == 1
    plugin = manager.plugins[0]
    assert isinstance(plugin, module.CheckpointExportPlugin)
    plugin.on_hf_export(str(tmp_path))
    assert plugin.export_dir == str(tmp_path)


def test_load_hook_runs_only_for_matching_plugins_and_replays_on_default(module, tmp_path):
    path = _write_plugin(
        tmp_path,
        "from torchturbo.dataset.plugins import DatasetPlugin\n"
        "from torchturbo.engine.checkpoint.plugins import CheckpointExportPlugin\n"
        "from torchturbo.plugins import register_plugin\n"
        "@register_plugin('e')\n"
        "class E(CheckpointExportPlugin):\n"
        "    def on_hf_export(self, export_dir): pass\n"
        "@register_plugin('d')\n"
        "class D(DatasetPlugin):\n"
        "    def __init__(self, config):\n"
        "        raise AssertionError('DatasetPlugin must stay lazy')\n",
    )
    seen = []
    manager = module.get_plugin_manager()
    manager.load([path])
    module.PluginManager.register_load_hook(module.CheckpointExportPlugin, seen.append)
    assert len(seen) == 1
    assert isinstance(seen[0], module.CheckpointExportPlugin)

    # Re-loading the same binding does not re-trigger the hook.
    manager.load([path])
    assert len(seen) == 1


def test_duplicate_binding_warning_omits_none_config(module, tmp_path, monkeypatch):
    plugin_file = _write_plugin(tmp_path, "MARKER = 1\n")
    warnings = []
    monkeypatch.setattr(
        module.logger,
        "warning_rank0",
        lambda msg, *args: warnings.append(msg % args),
    )
    module.PluginManager([plugin_file, plugin_file])
    assert warnings == [f"Ignoring duplicate --tt_plugin binding: {plugin_file}"]


def test_dataset_plugin_stateful_stream_defaults(module):
    plugin = module.DatasetPlugin()
    dataset = object()
    assert plugin.validate_training_config(None, micro_batch_size=1, max_length=128) is None
    assert plugin.get_dataloader(dataset) is None
    with pytest.raises(NotImplementedError):
        plugin.save_state(dataset, "/checkpoint-1", 1)
    with pytest.raises(NotImplementedError):
        plugin.load_state(dataset, "/checkpoint-1")
    assert plugin.close(dataset) is None
    assert plugin.labels_shifted is False
