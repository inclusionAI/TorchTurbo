"""Tests for the single-entry tensor cache."""

import torch

from torchturbo.utils.functools import cache


def test_cache_tracks_storage_views_versions_and_keyword_arguments():
    @cache
    def combine(value, *, bias):
        return value + bias

    source = torch.arange(6)
    view = source[::2]
    bias = torch.ones_like(view)
    first = combine(view, bias=bias)
    assert combine(source[::2], bias=bias.detach()) is first

    source.detach().add_(1)
    second = combine(view, bias=bias)
    assert second is not first
    torch.testing.assert_close(second, view + bias)

    bias.add_(2)
    third = combine(view, bias=bias)
    assert third is not second
    torch.testing.assert_close(third, view + bias)

    for different_view in (source[1::2], source[:3]):
        torch.testing.assert_close(combine(different_view, bias=bias), different_view + bias)

    last = combine(view, bias=bias)
    combine.cache_clear()
    assert combine(view, bias=bias) is not last


def test_cache_skips_inference_tensor_arguments():
    @cache
    def compute(value, *, offset=0):
        return value + offset

    regular = torch.zeros(2, dtype=torch.long)
    with torch.inference_mode():
        value = torch.tensor([2, 3])
        first = compute(value)
        value.add_(4)
        torch.testing.assert_close(compute(value), first + 4)

    # The positional Tensor has a version counter. Only the keyword value bypasses the cache.
    second = compute(regular, offset=value)
    with torch.inference_mode():
        value.add_(2)
    torch.testing.assert_close(compute(regular, offset=value), second + 2)


def test_inference_mode_with_regular_input_does_not_seed_training_cache():
    @cache
    def compute(value):
        return value + 1

    value = torch.ones(3)
    with torch.inference_mode():
        inferred = compute(value)
    assert inferred.is_inference()
    train_input = torch.ones(3, requires_grad=True)
    trained = compute(value)
    (trained * train_input).sum().backward()
    assert not trained.is_inference()
    assert compute(value) is trained
    torch.testing.assert_close(train_input.grad, trained)


def test_inference_mode_preserves_existing_training_cache():
    @cache
    def compute(value):
        return value + 1

    value = torch.ones(3)
    trained = compute(value)
    with torch.inference_mode():
        inferred = compute(value)
        assert inferred.is_inference()
        assert inferred is not trained
    assert compute(value) is trained
