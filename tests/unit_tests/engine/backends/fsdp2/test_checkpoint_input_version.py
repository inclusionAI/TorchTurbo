"""Check non-reentrant activation checkpoint input semantics with simulated transfers."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from torchturbo.engine.backends.fsdp2 import activation_checkpointing as ac


@pytest.fixture
def simulated_offload(monkeypatch):
    original = torch.Tensor.device
    move = torch.Tensor.to
    marked = set()
    offloaded = []

    def device(tensor):
        return torch.device("cuda") if id(tensor) in marked else original.__get__(tensor)

    def to(tensor, *args, **kwargs):
        target = kwargs.get("device", args[0] if args else None)
        if target in ("cpu", torch.device("cuda")):
            return tensor.clone()
        return move(tensor, *args, **kwargs)

    hooks = ac.saved_tensors_hooks

    def trace(pack, unpack):
        def traced(tensor):
            saved = pack(tensor)
            if saved.source is not None:
                offloaded.append(True)
            return saved
        return hooks(traced, unpack)

    # Device metadata differs by design in this CPU-only transfer simulation.
    monkeypatch.setattr(torch.Tensor, "device", property(device))
    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(ac, "saved_tensors_hooks", trace)
    return marked, offloaded


def test_temporary_view_and_mutated_base_use_native_version_check(simulated_offload):
    marked, copies = simulated_offload
    base = torch.arange(6.0, requires_grad=True)
    value = base[::2]
    marked.add(id(value))
    with ac.offload_checkpoint_input((value,), {}):
        result = checkpoint(lambda x: x.square().sum(), value, use_reentrant=False, determinism_check="none")
    marked.remove(id(value))
    del value
    with torch.no_grad():
        base.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        result.backward()
    assert not copies


def test_simulated_copy_preserves_gradients_and_checks_other_inputs(simulated_offload):
    marked, copies = simulated_offload
    value = torch.arange(5.0, requires_grad=True)
    other = torch.arange(5.0, requires_grad=True)
    marked.add(id(value))
    with ac.offload_checkpoint_input((value, other), {}):
        result = checkpoint(lambda a, b: (a * b).sum(), value, other, use_reentrant=False, determinism_check="none")
    result.backward()
    torch.testing.assert_close(value.grad, other.detach())
    torch.testing.assert_close(other.grad, value.detach())

    with ac.offload_checkpoint_input((value, other), {}):
        result = checkpoint(lambda a, b: (a * b).sum(), value, other, use_reentrant=False, determinism_check="none")
    with torch.no_grad():
        other.add_(1)
    with pytest.raises(RuntimeError, match="modified in place"):
        result.backward()
    assert len(copies) == 2


def test_aliased_inputs_are_not_offloaded(simulated_offload):
    marked, copies = simulated_offload
    value = torch.arange(5.0, requires_grad=True)
    alias = value.view_as(value)
    marked.add(id(value))
    with ac.offload_checkpoint_input((value, alias), {}):
        result = checkpoint(lambda a, b: (a * b).sum(), value, alias, use_reentrant=False, determinism_check="none")
    result.backward()
    torch.testing.assert_close(value.grad, 2 * value.detach())
    assert not copies


@pytest.mark.parametrize(
    ("make_input", "should_copy"),
    [
        pytest.param(lambda x: x.view_as(x), True, id="same-layout-view"),
        pytest.param(lambda x: x.T, True, id="transpose"),
        pytest.param(lambda x: x[:2], True, id="dense-prefix"),
        pytest.param(lambda x: x[:, 1:3], False, id="column-slice"),
        pytest.param(lambda x: x[:, ::2], False, id="strided-slice"),
        pytest.param(lambda x: x[1:], False, id="nonzero-offset"),
        pytest.param(lambda x: x[:1].expand_as(x), False, id="overlap"),
    ],
)
def test_checkpoint_preserves_layout_during_recompute(simulated_offload, make_input, should_copy):
    marked, copies = simulated_offload
    base = torch.arange(12.0).reshape(3, 4).requires_grad_()
    value = make_input(base)
    layouts = []

    def compute(x):
        layouts.append((x.stride(), x.storage_offset()))
        scale = 1 if x.is_contiguous() else 2
        return (x * scale).square().sum()

    expected = compute(value)
    expected_grad, = torch.autograd.grad(expected, base)
    marked.add(id(value))
    with ac.offload_checkpoint_input((value,), {}):
        result = checkpoint(compute, value, use_reentrant=False, determinism_check="none")
    marked.remove(id(value))
    result.backward()
    assert len(copies) == int(should_copy)
    assert layouts == [layouts[0]] * 3
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(base.grad, expected_grad, rtol=0, atol=0)


def test_offloaded_temporary_view_checks_live_base(simulated_offload):
    marked, copies = simulated_offload
    base = torch.arange(6.0, requires_grad=True)
    value = base.view_as(base)
    marked.add(id(value))
    with ac.offload_checkpoint_input((value,), {}):
        result = checkpoint(lambda x: x.square().sum(), value, use_reentrant=False, determinism_check="none")
    marked.remove(id(value))
    del value
    assert len(copies) == 1
    with torch.no_grad():
        base.add_(1)
    with pytest.raises(RuntimeError, match="modified in place"):
        result.backward()
