"""Tests for unified TurboModelSpec registration."""

from __future__ import annotations

import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig, PreTrainedModel

from torchturbo.engine.plugins import ModelPlugin
from torchturbo.models import (
    ImportRef,
    TurboModelSpec,
    TurboModel,
    registry,
    get_model_spec,
    register_model,
)
from torchturbo.models.plugins import ModelPluginConsumer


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


SPEC = TurboModelSpec(
    name="external_name",
    model_type=Config.model_type,
    model_cls=ImportRef(__name__, "Model"),
    config_cls=ImportRef(__name__, "Config"),
)


@pytest.fixture
def consumer(monkeypatch, isolated_model_registry):
    monkeypatch.setattr(AutoConfig, "register", Mock())
    monkeypatch.setattr(AutoModelForCausalLM, "register", Mock())
    return ModelPluginConsumer()


def test_missing_plugin_model_fails_before_config_registration(consumer):
    missing = replace(
        SPEC, name="missing", model_type="missing", model_cls=ImportRef(__name__, "MissingModel")
    )
    with pytest.raises(ImportError, match="MissingModel"):
        consumer.consume(ExamplePlugin(SPEC, missing))
    AutoConfig.register.assert_not_called()
    assert get_model_spec(SPEC.name) is None


@pytest.mark.parametrize("key", ["name", "model_type"])
def test_duplicate_plugin_model_is_rejected_before_import(consumer, key):
    builtin = get_model_spec("bailing_hybrid")
    spec = replace(SPEC, **{key: builtin.name}, model_cls=ImportRef(__name__, "MissingModel"))
    with pytest.raises(ValueError, match="Duplicate model registration .*bailing_hybrid"):
        consumer.consume(ExamplePlugin(spec))
    assert get_model_spec(builtin.name) is builtin


@pytest.mark.parametrize("conflicting", [
    SPEC,
    replace(SPEC, name="other", model_type=SPEC.name),
    replace(SPEC, name=SPEC.model_type, model_type="other"),
])
def test_batch_conflicts_fail_before_hf_registration(consumer, conflicting):
    with pytest.raises(ValueError, match="Duplicate model registration"):
        consumer.consume(ExamplePlugin(SPEC, conflicting))
    AutoConfig.register.assert_not_called()
    assert get_model_spec(SPEC.name) is None


def test_import_side_effect_cannot_be_overwritten(consumer, monkeypatch, tmp_path):
    module = "decorated_plugin_model"
    (tmp_path / f"{module}.py").write_text(
        f"from {__name__} import Config, Model, register_model\n"
        "@register_model(Config.model_type, Config)\n"
        "class Decorated(Model): pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = replace(SPEC, model_cls=ImportRef(module, "Model"))
    try:
        with pytest.raises(ValueError, match="Duplicate model registration"):
            consumer.consume(ExamplePlugin(spec))
        assert registry.get_model(Config.model_type).__name__ == "Decorated"
        assert get_model_spec(SPEC.name) is None
        AutoConfig.register.assert_called_once()
    finally:
        sys.modules.pop(module, None)


def test_auto_class_callback_cannot_overwrite_registration(consumer):
    class Other(Model):
        pass

    def register_inner(config, model, *, exist_ok):
        AutoModelForCausalLM.register.side_effect = None
        register_model(Config.model_type, Config)(Other)

    AutoModelForCausalLM.register.side_effect = register_inner
    with pytest.raises(ValueError, match="Duplicate model registration"):
        consumer.consume(ExamplePlugin(SPEC))
    assert registry.get_model(Config.model_type) is Other
    assert get_model_spec(SPEC.name) is None


def test_inconsistent_config_rejected_before_registration(consumer):
    with pytest.raises(ValueError, match="model_type"):
        consumer.consume(ExamplePlugin(replace(SPEC, model_type="other")))
    AutoConfig.register.assert_not_called()


def test_failed_auto_class_registration_does_not_publish_model(consumer):
    AutoModelForCausalLM.register.side_effect = ValueError("HF conflict")
    with pytest.raises(ValueError, match="HF conflict"):
        consumer.consume(ExamplePlugin(SPEC))
    assert get_model_spec(SPEC.name) is None
    assert get_model_spec(SPEC.model_type) is None


@pytest.mark.parametrize("field", ["model_cls", "config_cls", "auto_class"])
def test_model_spec_rejects_none_references(field):
    with pytest.raises(TypeError, match=field):
        replace(SPEC, **{field: None})


def test_builtin_templates_use_the_model_package():
    spec = get_model_spec("bailing_hybrid")
    assert spec.template_package == "torchturbo.models.bailing_hybrid"
    assert spec.get_module_path("lf_template") == "torchturbo.models.bailing_hybrid.lf_template"
