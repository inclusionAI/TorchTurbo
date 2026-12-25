"""Tests for unified TurboModelSpec registration."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock

import pytest
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig, PreTrainedModel

from torchturbo.engine.plugins import ModelPlugin
from torchturbo.models import (
    TurboModelSpec,
    TurboModel,
    registry,
    get_model_spec,
    register_model,
)
from torchturbo.models.plugins import _register_model_plugin


def test_decorator_registers_default_auto_class_before_name_binding(monkeypatch):
    monkeypatch.setattr(registry, "_MODELS", {})
    monkeypatch.setattr(AutoConfig, "register", Mock())
    monkeypatch.setattr(AutoModelForCausalLM, "register", Mock())

    class Config(PretrainedConfig):
        model_type = "decorated"

    @register_model("decorated", config_cls=Config, exist_ok=False)
    class Model(TurboModel, PreTrainedModel):
        config_class = Config

    AutoConfig.register.assert_called_once_with("decorated", Config, exist_ok=False)
    AutoModelForCausalLM.register.assert_called_once_with(Config, Model, exist_ok=False)
    assert registry.get_model("decorated") is Model


def test_spec_builds_module_paths_without_importing_the_package():
    spec = replace(get_model_spec("bailing_hybrid"), template_package="custom_model.hooks")
    assert spec.get_module_path("custom_template") == "custom_model.hooks.custom_template"


def test_plugin_without_template_package_skips_hooks():
    spec = replace(get_model_spec("bailing_hybrid"), template_package=None)
    assert spec.get_module_path("lf_template") is None


def test_iter_model_module_paths_yields_shared_packages_once(monkeypatch):
    spec = get_model_spec("bailing_hybrid")
    models = {
        "first": replace(spec, name="first", template_package="shared"),
        "unused": replace(spec, name="unused", template_package=None),
        "second": replace(spec, name="second", template_package="shared"),
        "third": replace(spec, name="third", template_package="other"),
    }
    monkeypatch.setattr(registry, "get_all_model_specs", lambda: models)

    assert list(registry.iter_model_module_paths("hooks")) == [
        ("first", "shared.hooks"),
        ("third", "other.hooks"),
    ]


def test_builtin_discovery_propagates_duplicate_registration(monkeypatch):
    spec = get_model_spec("bailing_hybrid")
    model_cls = registry.get_model(spec.name)
    config_cls = spec.config_cls
    monkeypatch.setattr(AutoConfig, "register", Mock())
    monkeypatch.setattr(AutoModelForCausalLM, "register", Mock())
    import_module = registry.importlib.import_module

    def import_builtin(name, package=None):
        if package == registry.__package__:
            register_model(spec.name, config_cls, exist_ok=True)(model_cls)
        return import_module(name, package)

    monkeypatch.setattr(registry.importlib, "import_module", import_builtin)
    with pytest.raises(ValueError, match="Duplicate model registration 'bailing_hybrid'"):
        registry._register_builtins()
    AutoConfig.register.assert_not_called()
    AutoModelForCausalLM.register.assert_not_called()
    assert get_model_spec(spec.name) is spec


class ExamplePlugin(ModelPlugin):
    plugin_name = "example"

    def __init__(self, *specs):
        super().__init__()
        self.specs = list(specs)

    def get_model_specs(self):
        return self.specs


class Config(PretrainedConfig):
    model_type = "external_type"


class Model(TurboModel, PreTrainedModel):
    config_class = Config


SPEC = TurboModelSpec(name="external_name", model_cls=Model)


@pytest.fixture
def isolated_registration(monkeypatch, isolated_model_registry):
    monkeypatch.setattr(AutoConfig, "register", Mock())
    monkeypatch.setattr(AutoModelForCausalLM, "register", Mock())


def test_plugin_uses_model_config_and_preserves_public_name(isolated_registration):
    _register_model_plugin(ExamplePlugin(SPEC))

    assert SPEC.config_cls is Config
    assert SPEC.model_type == Config.model_type
    assert get_model_spec(SPEC.name) is get_model_spec(Config.model_type) is SPEC
    AutoConfig.register.assert_called_once_with(Config.model_type, Config, exist_ok=True)
    AutoModelForCausalLM.register.assert_called_once_with(Config, Model, exist_ok=True)


def test_plugin_accepts_explicit_auto_class(isolated_registration):
    class CustomAutoClass:
        register = Mock()

    _register_model_plugin(ExamplePlugin(replace(SPEC, auto_class=CustomAutoClass)))

    CustomAutoClass.register.assert_called_once_with(Config, Model, exist_ok=True)
    AutoModelForCausalLM.register.assert_not_called()


@pytest.mark.parametrize("key", ["name", "model_type"])
def test_duplicate_plugin_model_is_rejected_before_hf_registration(isolated_registration, key):
    builtin = get_model_spec("bailing_hybrid")
    if key == "name":
        spec = replace(SPEC, name=builtin.name)
    else:
        spec = replace(SPEC, model_cls=builtin.model_cls)
    with pytest.raises(ValueError, match="Duplicate model registration .*bailing_hybrid"):
        _register_model_plugin(ExamplePlugin(spec))
    AutoConfig.register.assert_not_called()
    assert get_model_spec(builtin.name) is builtin


class AliasConfig(PretrainedConfig):
    model_type = SPEC.name


class AliasModel(Model):
    config_class = AliasConfig


@pytest.mark.parametrize("conflicting", [
    SPEC,
    replace(SPEC, name="other", model_cls=AliasModel),
    replace(SPEC, name=SPEC.model_type, model_cls=AliasModel),
])
def test_batch_conflicts_fail_before_hf_registration(isolated_registration, conflicting):
    with pytest.raises(ValueError, match="Duplicate model registration"):
        _register_model_plugin(ExamplePlugin(SPEC, conflicting))
    AutoConfig.register.assert_not_called()
    assert get_model_spec(SPEC.name) is None


def test_decorated_model_cannot_be_overwritten_by_plugin(isolated_registration):
    @register_model(Config.model_type, Config)
    class Decorated(Model):
        pass

    with pytest.raises(ValueError, match="Duplicate model registration"):
        _register_model_plugin(ExamplePlugin(SPEC))
    assert registry.get_model(Config.model_type) is Decorated
    assert get_model_spec(SPEC.name) is None
    AutoConfig.register.assert_called_once()


def test_auto_class_callback_cannot_overwrite_registration(isolated_registration):
    class Other(Model):
        pass

    def register_inner(config, model, *, exist_ok):
        AutoModelForCausalLM.register.side_effect = None
        register_model(Config.model_type, Config)(Other)

    AutoModelForCausalLM.register.side_effect = register_inner
    with pytest.raises(ValueError, match="Duplicate model registration"):
        _register_model_plugin(ExamplePlugin(SPEC))
    assert registry.get_model(Config.model_type) is Other
    assert get_model_spec(SPEC.name) is None


def test_decorator_rejects_mismatched_config(isolated_registration):
    with pytest.raises(ValueError, match="config_cls"):
        register_model(AliasConfig.model_type, AliasConfig)(Model)
    AutoConfig.register.assert_not_called()


def test_invalid_config_rejects_entire_batch_before_hf_registration(isolated_registration):
    class InvalidModel(Model):
        config_class = None

    invalid = TurboModelSpec(name="invalid", model_cls=InvalidModel)
    with pytest.raises(TypeError, match="config_class"):
        _register_model_plugin(ExamplePlugin(SPEC, invalid))
    AutoConfig.register.assert_not_called()
    assert get_model_spec(SPEC.name) is None


def test_failed_auto_class_registration_does_not_publish_model(isolated_registration):
    AutoModelForCausalLM.register.side_effect = ValueError("HF conflict")
    with pytest.raises(ValueError, match="HF conflict"):
        _register_model_plugin(ExamplePlugin(SPEC))
    assert get_model_spec(SPEC.name) is None
    assert get_model_spec(SPEC.model_type) is None


@pytest.mark.parametrize("field, message", [
    ("model_cls", "TurboModel subclass"),
    ("auto_class", "auto_class"),
])
def test_invalid_class_rejected_before_hf_registration(isolated_registration, field, message):
    with pytest.raises(TypeError, match=message):
        _register_model_plugin(ExamplePlugin(replace(SPEC, **{field: None})))
    AutoConfig.register.assert_not_called()


def test_builtin_templates_use_the_model_package():
    spec = get_model_spec("bailing_hybrid")
    assert spec.template_package == "torchturbo.models.bailing_hybrid"
    assert spec.get_module_path("lf_template") == "torchturbo.models.bailing_hybrid.lf_template"


def test_active_adapters_notified_on_model_registration(monkeypatch, isolated_registration):
    from torchturbo.registry import BaseAdapter
    from torchturbo.registry import registry as adapter_registry

    class SecondConfig(PretrainedConfig):
        model_type = "after_deactivate"

    class SecondModel(Model):
        config_class = SecondConfig

    seen: list[list[str]] = []

    class FakeAdapter(BaseAdapter):
        def detect(self) -> bool:
            return True

        def activate(self) -> None:
            self._active = True

        def deactivate(self) -> None:
            self._active = False

        def get_framework_version(self) -> str:
            return "1.0"

        def on_models_registered(self, specs) -> None:
            seen.append([spec.name for spec in specs])

    adapter = FakeAdapter()
    monkeypatch.setattr(adapter_registry, "_adapters", {"fake": (adapter, 0)})

    adapter.activate()
    _register_model_plugin(ExamplePlugin(SPEC))
    assert seen == [[SPEC.name]]

    adapter.deactivate()
    _register_model_plugin(
        ExamplePlugin(TurboModelSpec(name="after_deactivate", model_cls=SecondModel))
    )
    assert seen == [[SPEC.name]]
