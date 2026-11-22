"""External operator declarations and integration APIs.

Plugin authors use OpBinding with engine.plugins.OpPlugin. The other exported
symbols support framework integration. Adapter classes are implementation details.
"""

from __future__ import annotations

import inspect
import keyword
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import count
from typing import Any

import torch
from torch.utils._pytree import tree_leaves

from torchturbo.engine.plugins import OpPlugin, Plugin, PluginConsumer
from torchturbo.logging import get_logger
from torchturbo.runtime import TurboDevice

from .base import OpImpl, OpImplKind, OpSpec
from .registry import OpRegistry, registry as global_registry

logger = get_logger(__name__)

_IMPL_CLASS_IDS = count()


@dataclass(frozen=True, slots=True)
class OpBinding:
    """Bind an operator to callables imported or defined by the plugin author.

    For example, use ``target=torch.square`` rather than a module path string.
    Optional availability, backward, and setup_context hooks are also callables.
    """

    op_name: str
    impl_name: str
    target: Callable[..., Any]
    devices: tuple[TurboDevice, ...]
    kind: OpImplKind = OpImplKind.CUSTOM
    priority: int = 0
    availability: Callable[[], bool] | None = None
    backward: Callable[..., Any] | None = None
    setup_context: Callable[..., Any] | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.op_name, str)
            or not self.op_name.isidentifier()
            or keyword.iskeyword(self.op_name)
            or self.op_name.startswith("_")
        ):
            raise ValueError("OpBinding.op_name must be a public Python identifier.")
        if not isinstance(self.impl_name, str) or not self.impl_name:
            raise ValueError("OpBinding.impl_name must be a non-empty string.")
        for name, value in (
            ("target", self.target), ("availability", self.availability),
            ("backward", self.backward), ("setup_context", self.setup_context),
        ):
            if name != "target" and value is None:
                continue
            if isinstance(value, type) or not callable(value):
                raise TypeError(f"OpBinding.{name} must be a callable, not a class or string.")
        if self.setup_context is not None and self.backward is None:
            raise ValueError("setup_context requires an explicit backward binding.")
        devices = tuple(self.devices)
        if any(not isinstance(device, TurboDevice) for device in devices):
            raise TypeError("OpBinding.devices must contain TurboDevice values.")
        object.__setattr__(self, "devices", devices)
        spec = self.to_spec()
        object.__setattr__(self, "priority", spec.priority)

    def to_spec(self) -> OpSpec:
        """Return the existing dispatcher metadata for this binding."""
        return OpSpec(
            op_name=self.op_name, impl_name=self.impl_name,
            kind=self.kind, priority=self.priority, devices=self.devices,
        )


@dataclass(frozen=True, slots=True)
class OpPluginSpec:
    """Immutable operator configuration collected from an Engine plugin."""

    name: str
    bindings: tuple[OpBinding, ...]


class OpPluginConsumer(PluginConsumer):
    """Collect operator bindings for dispatcher construction."""

    def __init__(self) -> None:
        self._specs: dict[str, OpPluginSpec] = {}

    @property
    def specs(self) -> tuple[OpPluginSpec, ...]:
        return tuple(self._specs[name] for name in sorted(self._specs))

    def matches(self, plugin: Plugin) -> bool:
        return isinstance(plugin, OpPlugin)

    def consume(self, plugin: Plugin) -> None:
        if not isinstance(plugin, OpPlugin):
            raise TypeError("Expected an OpPlugin.")
        name = type(plugin).plugin_name
        if not isinstance(name, str) or not name or "::" in name:
            raise ValueError("Operator plugin name must be non-empty and cannot contain '::'.")
        if name in self._specs:
            raise ValueError(f"Duplicate plugin ID {name!r}.")
        bindings = tuple(plugin.get_bindings())
        for binding in bindings:
            if not isinstance(binding, OpBinding):
                raise TypeError("get_bindings() must return OpBinding values.")
            prefix = f"{name}::"
            if not binding.impl_name.startswith(prefix) or binding.impl_name == prefix:
                raise ValueError(f"impl_name must use the {prefix!r} namespace.")
        self._specs[name] = OpPluginSpec(name, bindings)


def normalize_plugin_specs(specs: Sequence[OpPluginSpec]) -> tuple[OpPluginSpec, ...]:
    """Freeze the collected operator configuration for singleton comparison."""
    if any(not isinstance(spec, OpPluginSpec) for spec in specs):
        raise TypeError("plugin_specs must contain OpPluginSpec values from the consumer.")
    result = tuple(sorted(specs, key=lambda spec: spec.name))
    if len({spec.name for spec in result}) != len(result):
        raise ValueError("Duplicate operator plugin IDs.")
    return result


class PluginOpImpl(OpImpl):
    """Share availability checks for external operator callables."""

    def __init__(self, plugin: OpPluginSpec, binding: OpBinding) -> None:
        self.binding = binding
        self.source = (
            f"plugin={plugin.name!r}, op_name={binding.op_name!r}, "
            f"impl_name={binding.impl_name!r}, target={binding.target!r}, "
            f"devices={[device.value for device in binding.devices]}"
        )
        self.unavailable_reason: str | None = None
        self._checked = False
        self.missing_dependency: ModuleNotFoundError | None = None

    def available(self) -> bool:
        if self._checked:
            return self.unavailable_reason is None
        try:
            if self.binding.availability is not None:
                available = self.binding.availability()
                if type(available) is not bool:
                    raise TypeError("Plugin availability must return bool.")
                if not available:
                    self.unavailable_reason = f"{self.source}: availability returned False"
                    self._checked = True
                    logger.warning_rank0("Unavailable plugin implementation: %s", self.unavailable_reason)
                    return False
        except ModuleNotFoundError as exc:
            self.missing_dependency = exc
            self.unavailable_reason = f"{self.source}: missing dependency {exc.name!r}: {exc}"
        except TypeError as exc:
            raise TypeError(f"Failed loading {self.source}: {exc}") from exc
        except Exception as exc:
            raise ValueError(f"Failed loading {self.source}: {exc}") from exc
        self._checked = True
        if self.unavailable_reason is not None:
            logger.warning_rank0("Unavailable plugin implementation: %s", self.unavailable_reason)
        else:
            logger.info_rank0("Available plugin implementation: %s", self.source)
        return self.unavailable_reason is None


class AutogradOpImpl(PluginOpImpl):
    """Reuse the target's own autograd support.

    This adapter does not automatically generate backward for black-box kernels.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        try:
            result = self.binding.target(*args, **kwargs)
            if torch.is_grad_enabled():
                inputs = tree_leaves((args, kwargs))
                outputs = [item for item in tree_leaves(result)
                           if isinstance(item, torch.Tensor) and (item.is_floating_point() or item.is_complex())]
                if (
                    any(isinstance(item, torch.Tensor) and item.requires_grad for item in inputs)
                    and outputs
                    and not any(item.requires_grad for item in outputs)
                ):
                    raise RuntimeError(f"{self.source}: output is disconnected from autograd; provide backward.")
            return result
        except Exception as exc:
            exc.add_note(f"Calling {self.source}.")
            raise


class ExplicitBackwardOpImpl(PluginOpImpl):
    """Execute an external target with the backward explicitly supplied by its binding."""

    def __init__(self, plugin: OpPluginSpec, binding: OpBinding) -> None:
        super().__init__(plugin, binding)
        self._function: type[torch.autograd.Function] | None = None
        self._signature: inspect.Signature | None = None

    def available(self) -> bool:
        if not super().available():
            return False
        try:
            self._ensure_function()
        except Exception as exc:
            exc.add_note(f"Preparing {self.source}.")
            raise
        return True

    def _ensure_function(self) -> None:
        if self._function is None:
            assert self.binding.backward is not None
            self._function = self._wrap_backward(
                self.binding.target, self.binding.backward, self.binding.setup_context,
            )

    def _wrap_backward(
        self,
        target: Callable[..., Any],
        backward_fn: Callable[..., Any],
        setup: Callable[..., Any] | None,
    ) -> type[torch.autograd.Function]:
        source = self.source
        signature = inspect.signature(target)
        if any(
            parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            for parameter in signature.parameters.values()
        ):
            raise TypeError("Explicit backward targets need a fixed signature; use a wrapper for *args/**kwargs.")
        self._signature = signature

        class PluginFunction(torch.autograd.Function):
            @staticmethod
            def forward(*args: Any) -> Any:
                arguments = inspect.BoundArguments(signature, dict(zip(signature.parameters, args)))
                output = target(*arguments.args, **arguments.kwargs)
                if not (
                    isinstance(output, torch.Tensor)
                    or (isinstance(output, tuple) and all(
                        value is None or isinstance(value, torch.Tensor) for value in output
                    ))
                ):
                    raise TypeError("Explicit backward targets must return a Tensor or a flat tuple of Tensors/None.")
                return output

            @staticmethod
            def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
                if setup is not None:
                    setup(ctx, inputs, output)

            @staticmethod
            def backward(ctx: Any, *grad_outputs: Any) -> Any:
                try:
                    return backward_fn(ctx, *grad_outputs)
                except Exception as exc:
                    exc.add_note(f"Backward for {source}.")
                    raise

        return PluginFunction

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        try:
            self._ensure_function()
            assert self._function is not None
            assert self._signature is not None
            arguments = self._signature.bind(*args, **kwargs)
            arguments.apply_defaults()
            values = tuple(arguments.arguments.values())
            for value in values:
                if not isinstance(value, torch.Tensor) and any(
                    isinstance(leaf, torch.Tensor) for leaf in tree_leaves(value)
                ):
                    raise TypeError("Explicit backward does not accept nested tensor inputs; flatten them in a wrapper.")
            return self._function.apply(*values)
        except Exception as exc:
            exc.add_note(f"Calling {self.source}.")
            raise


def _bind_impl_class(
    plugin: OpPluginSpec, binding: OpBinding,
) -> type[OpImpl]:
    """Create a runtime-only class, not an importable or pickleable module member."""
    base = AutogradOpImpl if binding.backward is None else ExplicitBackwardOpImpl
    plugin_name = "".join(char if char.isalnum() else "_" for char in plugin.name)
    class_name = f"BoundOp_{plugin_name}_{next(_IMPL_CLASS_IDS)}"

    def initialize(self: PluginOpImpl) -> None:
        base.__init__(self, plugin, binding)

    return type(class_name, (base,), {
        "__module__": f"{__name__}._generated",
        "__qualname__": class_name,
        "__op_spec__": binding.to_spec(),
        "__init__": initialize,
    })


def _validate_plugin_impls(
    impl_classes: Mapping[str, type[OpImpl]],
    *,
    registry: OpRegistry,
) -> None:
    """Validate plugin classes before they enter the common implementation loader."""
    if not impl_classes:
        return
    registered_specs = registry.list()
    impl_names = {spec.impl_name for spec in registered_specs}
    for impl_name, impl_cls in impl_classes.items():
        if not isinstance(impl_cls, type) or not issubclass(impl_cls, OpImpl):
            raise TypeError(
                f"plugin_impls[{impl_name!r}] must be an OpImpl subclass, got {impl_cls!r}."
            )
        spec = impl_cls.op_spec()
        if impl_name != spec.impl_name:
            raise ValueError(
                f"Implementation key {impl_name!r} does not match OpSpec {spec.impl_name!r}."
            )
        if impl_name in impl_names:
            raise ValueError(f"Duplicate op implementation {impl_name!r}.")
        impl_names.add(impl_name)


def create_plugin_impls(
    specs: Sequence[OpPluginSpec], *, registry: OpRegistry | None = None,
) -> dict[str, type[OpImpl]]:
    """Adapt and validate bindings without calling targets or creating a dispatcher.

    Pass the destination registry when using a dispatcher-local registry.
    Otherwise, validation uses the shared operator registry.
    """
    impl_classes: dict[str, type[OpImpl]] = {}
    for plugin in normalize_plugin_specs(specs):
        for binding in plugin.bindings:
            if binding.impl_name in impl_classes:
                raise ValueError(f"Duplicate op implementation {binding.impl_name!r} in plugin {plugin.name!r}.")
            impl_classes[binding.impl_name] = _bind_impl_class(
                plugin, binding,
            )
    _validate_plugin_impls(
        impl_classes, registry=global_registry if registry is None else registry,
    )
    return impl_classes


__all__ = [
    "OpBinding",
    "OpPluginConsumer",
    "OpPluginSpec",
    "create_plugin_impls",
    "normalize_plugin_specs",
]
