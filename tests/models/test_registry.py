"""Tests for unified TurboModelSpec registration."""

from __future__ import annotations

from torchturbo.models.registry import get_all_model_specs, get_model_spec


def test_builtin_models_are_stored_as_specs_with_framework_integrations():
    spec = get_model_spec("bailing_hybrid")
    assert spec is not None
    assert not hasattr(spec, "source")
    assert not hasattr(spec, "msswift_model_type")
    assert not hasattr(spec, "llamafactory_template")
    assert spec.integrations == {
        "msswift": "torchturbo.models.bailing_hybrid.swift_template",
        "llamafactory_v0": "torchturbo.models.bailing_hybrid.lf_template",
    }


def test_all_registry_entries_expose_the_same_spec_shape():
    specs = get_all_model_specs()
    assert specs
    assert all(spec.name for spec in specs.values())
    assert all(not hasattr(spec, "source") for spec in specs.values())
    assert all(not hasattr(spec, "msswift_model_type") for spec in specs.values())
    assert all(not hasattr(spec, "llamafactory_template") for spec in specs.values())
