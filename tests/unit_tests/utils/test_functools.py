"""Tests for the single-entry tensor cache."""

import torch

from torchturbo.utils.functools import cache


def test_cache_invalidates_mutated_tensors():
    @cache
    def combine(value, *, bias):
        return value + bias

    source = torch.arange(6)
    view = source[::2]
    bias = torch.ones_like(view)
    cached = combine(view, bias=bias)
    assert combine(source[::2], bias=bias.detach()) is cached

    for tensor in (source, bias):
        tensor.detach().add_(1)
        updated = combine(view, bias=bias)
        assert updated is not cached
        torch.testing.assert_close(updated, view + bias)
        cached = updated

    combine.cache_clear()
    assert combine(view, bias=bias) is not cached


def test_cache_bypasses_inference():
    @cache
    def compute(value, *, offset=1):
        return value + offset

    value = torch.ones(2, requires_grad=True)
    with torch.inference_mode():
        assert compute(value).is_inference()
        inference_tensor = torch.ones(2)

    trained = compute(value)
    assert not trained.is_inference()
    trained.sum().backward()
    torch.testing.assert_close(value.grad, torch.ones_like(value))

    with torch.inference_mode():
        assert compute(value).is_inference()
    assert compute(value) is trained

    assert compute(inference_tensor) is not compute(inference_tensor)
    before = compute(value, offset=inference_tensor)
    with torch.inference_mode():
        inference_tensor.add_(2)
    torch.testing.assert_close(compute(value, offset=inference_tensor), before + 2)
