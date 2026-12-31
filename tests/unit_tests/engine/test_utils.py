"""Tests for dependency-light engine utilities."""

import pytest
import torch
import torch.nn as nn

from torchturbo.engine.utils import (
    compress_fqns,
    has_meta_tensor,
    is_dora_magnitude_param,
    is_peft_adapter_param,
    strip_peft_prefix,
    validate_signature,
)


def test_validate_signature_requires_explicit_keyword_with_exact_default():
    def supported(*, flag=False):
        pass

    def kwargs_only(**kwargs):
        pass

    def wrong_default(*, flag=0):
        pass

    def positional_only(flag=False, /):
        pass

    validate_signature(supported, flag=False)
    for function in (kwargs_only, wrong_default, positional_only):
        with pytest.raises(TypeError, match="flag"):
            validate_signature(function, flag=False)


def test_strip_peft_prefix_normalizes_wrapped_names():
    name = "base_model.model.model.layers.0.mlp.experts.base_layer.weight1"

    assert strip_peft_prefix(name) == "model.layers.0.mlp.experts.weight1"


@pytest.mark.parametrize(
    "name",
    [
        "model.layers.0.q_proj.lora_A.default.weight",
        "model.layers.0.q_proj.lora_B.default.weight",
        "model.layers.0.q_proj.lora_magnitude_vector.default.weight",
    ],
)
def test_is_peft_adapter_param_recognizes_lora_and_dora_state(name):
    assert is_peft_adapter_param(name)


def test_is_dora_magnitude_param_is_specific_to_dora_state():
    assert is_dora_magnitude_param(
        "model.layers.0.q_proj.lora_magnitude_vector.default.weight"
    )
    assert not is_dora_magnitude_param(
        "model.layers.0.q_proj.lora_A.default.weight"
    )


def test_has_meta_tensor_returns_parameters_and_buffers():
    model = nn.Module()
    model.register_parameter(
        "weight", nn.Parameter(torch.empty(1, device="meta"))
    )
    model.register_buffer("persistent_meta", torch.empty(1, device="meta"))
    model.register_buffer("persistent_cpu", torch.ones(1))

    child = nn.Module()
    child.register_buffer(
        "runtime", torch.empty(1, device="meta"), persistent=False
    )
    model.add_module("child", child)

    assert has_meta_tensor(model) == [
        "weight",
        "persistent_meta",
        "child.runtime",
    ]


def test_has_meta_tensor_ignores_none_buffers():
    model = nn.Module()
    model.register_buffer("runtime", None, persistent=False)

    assert has_meta_tensor(model) == []


def test_compress_fqns_merges_consecutive_numeric_runs_per_subtree():
    fqns = [
        "model.layers.0",
        "model.layers.0.mlp",
        "model.layers.1",
        "model.layers.1.mlp",
        "model.layers.10",
        "model.layers.10.mlp",
    ]

    assert compress_fqns(fqns) == [
        "model.layers.[0~1]",
        "model.layers.[0~1].mlp",
        "model.layers.10",
        "model.layers.10.mlp",
    ]


def test_compress_fqns_keeps_parent_and_root_modules_next_to_children():
    # A parent listed together with its child must not be swallowed by the trie.
    fqns = ["model.visual", "model.visual.merger", "", "model.visual.merger.weight"]

    assert compress_fqns(fqns) == [
        "<root>",
        "model.visual",
        "model.visual.merger",
        "model.visual.merger.weight",
    ]


def test_compress_fqns_only_merges_equal_subtrees_under_consecutive_indices():
    fqns = ["layers.0", "layers.1.attn", "layers.2", "layers.4", "layers.5"]

    assert compress_fqns(fqns) == [
        "layers.0",
        "layers.1.attn",
        "layers.2",
        "layers.[4~5]",
    ]


def test_compress_fqns_orders_segments_and_accepts_empty_input():
    fqns = ["layers.10", "layers.2.mlp", "layers.2", "blocks.b", "blocks.a"]

    assert compress_fqns(fqns) == [
        "blocks.a",
        "blocks.b",
        "layers.2",
        "layers.2.mlp",
        "layers.10",
    ]
    assert compress_fqns([]) == []
