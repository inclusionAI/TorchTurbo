from __future__ import annotations

import importlib
import logging
import sys
from types import ModuleType

import pytest
import torch

from torchturbo.engine.plugins import OpPlugin, PluginManager, register_plugin
from torchturbo.ops import (
    OpBinding,
    OpDispatcher,
    OpPolicy,
    OpRegistry,
    get_or_create_ops,
)
from torchturbo.ops.plugins import (
    OpPluginConsumer,
    OpPluginSpec,
)
from torchturbo.ops.registry import registry
from torchturbo.runtime import TurboDevice
from torchturbo.runtime.cpu import CpuRuntime


@pytest.fixture
def plugin_module(monkeypatch):
    monkeypatch.setattr(logging.getLogger("torchturbo"), "propagate", True)
    monkeypatch.setattr(registry, "_specs", list(registry._specs))
    monkeypatch.setattr(registry, "_specs_by_impl", dict(registry._specs_by_impl))
    module = ModuleType("external_tt_plugin")
    module.square = lambda x: x.square()
    module.detached = lambda x: x.detach().square()
    module.unavailable = lambda: False
    module.invalid_availability = lambda: "yes"

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])

    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return 2 * x * grad_output

    module.setup_context = setup_context
    module.backward = backward
    return module


def missing_dependency():
    raise ModuleNotFoundError(
        "Optional dependency is missing", name="missing_tt_plugin_dependency",
    )


def binding(**kwargs):
    return OpBinding(
        **{
            "op_name": "plugin_square",
            "impl_name": "external::square",
            "target": torch.square,
            "devices": (TurboDevice.CPU,),
            **kwargs,
        }
    )


def test_register_impls_registers_without_executing_targets():
    def target(x):
        pytest.fail("Registration must not execute targets")

    local = OpRegistry()
    spec = OpPluginSpec("external", [binding(target=target)])
    impls = spec.register_impls(registry=local)
    assert set(impls) == {"external::square"}
    registered = local.get_by_impl_name("external::square")
    assert registered.op_name == "plugin_square"
    assert registered.devices == (TurboDevice.CPU,)
    with pytest.raises(ValueError, match="Duplicate op implementation"):
        spec.register_impls(registry=local)


@pytest.mark.parametrize("invalid_impl", [object])
def test_plugin_impls_rejects_non_impl_classes(invalid_impl, monkeypatch):
    plugins = importlib.import_module("torchturbo.ops.plugins")
    monkeypatch.setattr(plugins, "_bind_impl_class", lambda *args: invalid_impl)
    with pytest.raises(TypeError, match=r"plugin_impls\['external::square'\].*OpImpl subclass"):
        OpPluginSpec("external", [binding()]).register_impls(registry=OpRegistry())


def test_plugin_impls_rejects_mismatched_key(monkeypatch):
    plugins = importlib.import_module("torchturbo.ops.plugins")
    impls = OpPluginSpec("external", [binding()]).register_impls(registry=OpRegistry())
    monkeypatch.setattr(
        plugins, "_bind_impl_class", lambda *args: impls["external::square"],
    )
    with pytest.raises(ValueError, match="does not match OpSpec"):
        OpPluginSpec("external", [
            binding(impl_name="external::wrong"),
        ]).register_impls(registry=OpRegistry())


def _plugin_specs_from_classes(classes):
    class FixedSpec(OpPluginSpec):
        def register_impls(self, *, registry):
            for impl_cls in classes.values():
                registry.register(impl_cls.op_spec())
            return classes
    return [FixedSpec("test", [])] if classes else []


def plugin_dispatcher(specs, **kwargs):
    return OpDispatcher(plugin_specs=specs, **kwargs)


@pytest.mark.parametrize("op_name", ["status", "refresh", "statistics"])
def test_common_loader_discovers_new_control_names(monkeypatch, op_name):
    class ExtendedDispatcher(OpDispatcher):
        def __init__(self, **kwargs):
            self.statistics = {}
            super().__init__(**kwargs)

        @property
        def status(self):
            return "ready"

        def refresh(self):
            pass

    local_registry = OpRegistry()
    classes = OpPluginSpec("external", [binding(op_name=op_name)]).register_impls(registry=OpRegistry())
    monkeypatch.setattr(
        ExtendedDispatcher, "_collect_provider_impl_sources", lambda self, device: {},
    )
    with pytest.raises(ValueError, match="op_name.*conflicts with the dispatcher API"):
        ExtendedDispatcher(
            device_runtime=CpuRuntime(), registry=local_registry, plugin_specs=_plugin_specs_from_classes(classes),
        )


@pytest.mark.parametrize(("source", "op_name"), [
    ("provider", "registry"),
    ("plugin", "log_ops_selection"),
    ("plugin", "get_impl"),
])
def test_common_loader_rejects_control_names_from_every_source(monkeypatch, source, op_name):
    from torchturbo.ops import OpImpl, OpSpec

    spec = OpSpec(op_name=op_name, impl_name="test::reserved")

    class ReservedImpl(OpImpl):
        __op_spec__ = spec

        def __call__(self, x):
            return x

    local_registry = OpRegistry()
    classes = {spec.impl_name: ReservedImpl}
    providers = classes if source == "provider" else {}
    plugins = classes if source == "plugin" else {}
    if source == "provider":
        local_registry.register(spec)
    monkeypatch.setattr(
        OpDispatcher, "_collect_provider_impl_sources", lambda self, device: providers,
    )
    with pytest.raises(ValueError, match="op_name.*conflicts with the dispatcher API"):
        OpDispatcher(
            device_runtime=CpuRuntime(), registry=local_registry, plugin_specs=_plugin_specs_from_classes(plugins),
        )


@pytest.mark.parametrize("source", ["provider", "plugin"])
def test_common_loader_allows_existing_facade_names(monkeypatch, source):
    from torchturbo.ops import OpImpl, OpSpec

    spec = OpSpec(op_name="causal_conv1d", impl_name="test::facade")

    class FacadeImpl(OpImpl):
        __op_spec__ = spec

        def __call__(self, *args, **kwargs):
            return args[0]

    local_registry = OpRegistry()
    classes = {spec.impl_name: FacadeImpl}
    providers = classes if source == "provider" else {}
    plugins = classes if source == "plugin" else {}
    if source == "provider":
        local_registry.register(spec)
    monkeypatch.setattr(
        OpDispatcher, "_collect_provider_impl_sources", lambda self, device: providers,
    )
    ops = OpDispatcher(
        device_runtime=CpuRuntime(), registry=local_registry, plugin_specs=_plugin_specs_from_classes(plugins),
    )
    assert ops._impl_classes[spec.impl_name] is FacadeImpl
    assert ops.registry.get_by_impl_name(spec.impl_name) == spec


def test_common_loader_rejects_cross_source_overwrites():
    classes = OpPluginSpec("external", [binding()]).register_impls(registry=OpRegistry())

    class DuplicateSourceDispatcher(OpDispatcher):
        def _load_impl_classes(self, *sources):
            return super()._load_impl_classes(*sources, classes)

    with pytest.raises(ValueError, match="Duplicate op implementation"):
        DuplicateSourceDispatcher(
            device_runtime=CpuRuntime(), registry=OpRegistry(), plugin_specs=_plugin_specs_from_classes(classes),
        )


def dispatcher(module, *bindings, **kwargs):
    selected = list(bindings) or [binding(target=module.square)]

    @register_plugin("external")
    class ExternalOps(OpPlugin):
        def get_bindings(self):
            return selected

    consumer = OpPluginConsumer()
    consumer.consume(ExternalOps())
    module.plugin = consumer.specs[0]
    return plugin_dispatcher(
        consumer.specs,
        device_runtime=CpuRuntime(), registry=_test_registry(),
        **kwargs,
    )


def _test_registry():
    OpDispatcher(device_runtime=CpuRuntime(), registry=registry)
    local_registry = OpRegistry()
    for spec in registry.list():
        local_registry.register(spec)
    return local_registry


def test_plugin_metadata_uses_global_registry(plugin_module, monkeypatch):
    singleton = importlib.import_module("torchturbo.ops.ops")
    monkeypatch.setattr(singleton, "_OPS", None)
    spec = OpPluginSpec("external", [binding()])
    OpDispatcher(device_runtime=CpuRuntime(), registry=registry)
    ops = get_or_create_ops(device_runtime=CpuRuntime(), plugin_specs=[spec])
    assert ops.registry is registry
    assert registry.get_by_impl_name("external::square") == spec.bindings[0].to_spec()
    assert get_or_create_ops(device_runtime=CpuRuntime(), plugin_specs=[spec]) is ops
    torch.testing.assert_close(ops.plugin_square(torch.tensor([2.])), torch.tensor([4.]))


def test_generated_plugin_implementation_names_are_unique(plugin_module):
    square = dispatcher(plugin_module, binding())
    cube = dispatcher(plugin_module, binding(target=lambda x: x.pow(3)))
    for ops in (square, cube):
        impl_cls = ops._impl_classes["external::square"]
        assert type(ops._impls["external::square"]) is impl_cls
        assert impl_cls.__module__ == "torchturbo.ops.plugins._generated"
        assert impl_cls.__name__.startswith("BoundOp_external_")
        assert impl_cls.__qualname__ == impl_cls.__name__
        assert impl_cls.__module__ not in sys.modules
    assert square._impl_classes["external::square"].__qualname__ != cube._impl_classes["external::square"].__qualname__



def test_target_accepts_direct_callables(plugin_module):
    def power(x, exponent=3):
        return x.pow(exponent)

    class Cube:
        def __call__(self, x):
            return power(x)

    target = Cube()
    declaration = binding(target=target)
    assert declaration.target is target
    ops = dispatcher(plugin_module, declaration)
    x = torch.randn(3, dtype=torch.double, requires_grad=True)
    torch.testing.assert_close(ops.plugin_square(x), x.pow(3))
    assert torch.autograd.gradcheck(ops.plugin_square, (x,))


@pytest.mark.parametrize("signature", ["args", "kwargs", "builtin"])
def test_explicit_backward_rejects_invalid_signature_at_construction(plugin_module, signature):
    def positional(*args):
        pytest.fail("Construction must not execute the target")

    def keyword(**kwargs):
        pytest.fail("Construction must not execute the target")

    target = {"args": positional, "kwargs": keyword, "builtin": torch.square}[signature]
    error_type = ValueError if signature == "builtin" else TypeError
    message = "no signature found" if signature == "builtin" else "fixed signature"
    with pytest.raises(error_type, match=message) as error:
        dispatcher(plugin_module, binding(target=target, backward=plugin_module.backward))
    assert any("external::square" in note for note in error.value.__notes__)


def test_unavailable_explicit_backward_skips_signature_validation(plugin_module):
    def target(*args):
        pytest.fail("Unavailable target must not execute")

    ops = dispatcher(plugin_module, binding(
        target=target, backward=plugin_module.backward,
        availability=plugin_module.unavailable,
    ))
    with pytest.raises(RuntimeError, match="external::square"):
        ops.plugin_square(torch.ones(2))


def test_explicit_backward_takes_precedence(plugin_module):
    plugin_module.custom_backward = lambda ctx, grad: grad * 7
    ops = dispatcher(
        plugin_module,
        binding(target=plugin_module.square, backward=plugin_module.custom_backward),
    )
    impl = ops._impls["external::square"]
    function = impl._function
    assert function is not None
    assert impl.available()
    assert impl._function is function
    x = torch.ones(3, requires_grad=True)
    ops.plugin_square(x).sum().backward()
    assert impl._function is function
    torch.testing.assert_close(x.grad, torch.full_like(x, 7))


def test_availability_missing_dependency_keeps_fallback_diagnostics(plugin_module, caplog):
    caplog.set_level(logging.INFO, logger="torchturbo.ops.dispatcher")
    ops = dispatcher(plugin_module, binding(
        op_name="swiglu", priority=500,
        availability=missing_dependency,
    ))
    assert ops.swiglu(torch.ones(2, 4)).shape == (2, 2)
    ops.log_ops_selection()
    assert "missing_tt_plugin_dependency" in caplog.text
    assert "Unavailable plugin implementation" in caplog.text
    assert "fallback" in caplog.text
    assert "missing dependency 'missing_tt_plugin_dependency'" in caplog.text
    with pytest.raises(RuntimeError, match="Invalid override"):
        dispatcher(plugin_module, plugin_module.plugin.bindings[0],
                   overrides={"swiglu": "external::square"})
    with pytest.raises(RuntimeError, match="external::square"):
        ops.swiglu(torch.ones(2, 4), impl="external::square")
    assert isinstance(ops._impls["external::square"].missing_dependency, ModuleNotFoundError)


def test_detached_output_errors_with_source(plugin_module):
    ops = dispatcher(plugin_module, binding(target=plugin_module.detached))
    with pytest.raises(RuntimeError, match="external::square.*autograd"):
        ops.plugin_square(torch.ones(2, requires_grad=True))


def test_policy_override_and_callsite_selection(plugin_module):
    custom = binding(op_name="swiglu", target=plugin_module.square, priority=500)
    ops = dispatcher(plugin_module, custom)
    x = torch.randn(2, 4)
    torch.testing.assert_close(ops.swiglu(x), x.square())
    assert ops.swiglu(x, impl="torch_swiglu").shape == (2, 2)
    native = dispatcher(plugin_module, custom, default_policy=OpPolicy.NATIVE)
    assert native.swiglu(x).shape == (2, 2)
    override = dispatcher(plugin_module, custom, overrides={"swiglu": "torch_swiglu"})
    assert override.swiglu(x).shape == (2, 2)
    torch.testing.assert_close(override.swiglu(x, impl="external::square"), x.square())


@pytest.mark.parametrize(("field", "value"), [
    ("target", "torch:square"), ("target", None), ("backward", object),
])
def test_binding_rejects_non_callable_fields(field, value):
    with pytest.raises(TypeError, match=f"OpBinding.{field}"):
        binding(**{field: value})


def test_availability_failure_and_invalid_return(plugin_module, caplog):
    ops = dispatcher(plugin_module, binding(availability=plugin_module.unavailable))
    with pytest.raises(RuntimeError, match="external::square"):
        ops.plugin_square(torch.ones(2))
    assert "availability returned False" in caplog.text
    with pytest.raises(TypeError, match="bool"):
        dispatcher(plugin_module, binding(availability=plugin_module.invalid_availability))


def test_execution_error_never_falls_back(plugin_module):
    def fail(x):
        raise ValueError("kernel failed")

    plugin_module.fail = fail
    ops = dispatcher(plugin_module, binding(
        op_name="swiglu", target=plugin_module.fail, priority=500
    ))
    with pytest.raises(ValueError, match="kernel failed") as error:
        ops.swiglu(torch.ones(2, 4))
    assert any("external::square" in note for note in error.value.__notes__)


def test_conflicting_bindings_rejected(plugin_module):
    with pytest.raises(ValueError, match="external::square"):
        dispatcher(plugin_module, binding(), binding())


@pytest.mark.parametrize("op_name", ["_private", "not-valid"])
def test_invalid_op_identifiers_rejected(plugin_module, op_name):
    with pytest.raises(ValueError, match="op_name"):
        dispatcher(plugin_module, binding(op_name=op_name))


def test_consumer_rejects_invalid_bindings():
    @register_plugin("external")
    class InvalidOps(OpPlugin):
        def get_bindings(self):
            return ["invalid"]

    with pytest.raises(TypeError, match="OpBinding"):
        OpPluginConsumer().consume(InvalidOps())


def test_setup_context_requires_backward(plugin_module):
    with pytest.raises(ValueError, match="backward"):
        binding(setup_context=plugin_module.setup_context)


def test_singleton_compares_plugins(plugin_module, monkeypatch):
    singleton = importlib.import_module("torchturbo.ops.ops")
    monkeypatch.setattr(singleton, "_OPS", None)
    spec = OpPluginSpec("external", [binding()])
    specs = [spec]
    ops = get_or_create_ops(device_runtime=CpuRuntime(), plugin_specs=specs)
    specs.clear()
    assert get_or_create_ops(device_runtime=CpuRuntime(), plugin_specs=[spec]) is ops
    with pytest.raises(RuntimeError, match="plugin_specs"):
        get_or_create_ops(device_runtime=CpuRuntime())
    changed = OpPluginSpec("external", [binding(target=plugin_module.detached)])
    with pytest.raises(RuntimeError, match="plugin_specs"):
        get_or_create_ops(device_runtime=CpuRuntime(), plugin_specs=[changed])


def test_failed_initialization_keeps_registered_metadata(plugin_module, monkeypatch):
    singleton = importlib.import_module("torchturbo.ops.ops")
    monkeypatch.setattr(singleton, "_OPS", None)
    spec = OpPluginSpec("external", [binding()])
    with pytest.raises(RuntimeError, match="Invalid override"):
        get_or_create_ops(device_runtime=CpuRuntime(), plugin_specs=[spec],
                          overrides={"plugin_square": "missing"})
    assert singleton._OPS is None
    assert registry.get_by_impl_name("external::square") == spec.bindings[0].to_spec()


def test_missing_dependency_diagnostic_survives_later_unavailable_candidate(plugin_module, caplog):
    ops = dispatcher(
        plugin_module,
        binding(availability=missing_dependency, priority=100),
        binding(impl_name="external::unavailable", availability=plugin_module.unavailable),
    )
    with pytest.raises(RuntimeError, match="external::square"):
        ops.plugin_square(torch.ones(2))
    assert "missing_tt_plugin_dependency" in caplog.text
    assert isinstance(ops._impls["external::square"].missing_dependency, ModuleNotFoundError)


def test_same_priority_uses_impl_name_not_registration_order(plugin_module):
    plugin_module.cube = lambda x: x.pow(3)
    first = binding(impl_name="external::z", target=plugin_module.cube)
    second = binding(impl_name="external::a")
    x = torch.tensor([2.0])
    torch.testing.assert_close(dispatcher(plugin_module, first, second).plugin_square(x), x.square())
    torch.testing.assert_close(dispatcher(plugin_module, second, first).plugin_square(x), x.square())


@pytest.mark.parametrize("mode", ["device", "policy", "priority"])
def test_filtered_availability_is_never_called(plugin_module, mode):
    def unexpected_probe():
        pytest.fail("Filtered implementation must not probe availability")

    skipped = binding(availability=unexpected_probe, priority=-100)
    options = {}
    bindings = [skipped]
    if mode == "device":
        bindings = [binding(availability=unexpected_probe, devices=(TurboDevice.NPU,))]
    elif mode == "policy":
        options["default_policy"] = OpPolicy.NATIVE
    else:
        bindings = [skipped, binding(impl_name="external::selected")]
    ops = dispatcher(plugin_module, *bindings, **options)
    if mode == "device":
        with pytest.raises(RuntimeError, match="does not support"):
            ops.plugin_square(torch.ones(2), impl="external::square")


def test_strict_custom_does_not_fall_back_to_native(plugin_module):
    ops = dispatcher(plugin_module, binding(
        op_name="swiglu", availability=plugin_module.unavailable
    ), default_policy=OpPolicy.CUSTOM)
    with pytest.raises(RuntimeError, match="policy=custom"):
        ops.swiglu(torch.ones(2, 4))


def test_explicit_backward_handles_multiple_inputs_outputs_and_context(plugin_module):
    plugin_module.pair = lambda x, y, scale: ((x * y * scale).detach(), (x + y).detach())

    def setup(ctx, inputs, output):
        x, y, ctx.scale = inputs
        ctx.save_for_backward(x, y)

    def backward(ctx, grad_product, grad_sum):
        x, y = ctx.saved_tensors
        return grad_product * y * ctx.scale + grad_sum, grad_product * x * ctx.scale + grad_sum, None

    plugin_module.setup_pair = setup
    plugin_module.backward_pair = backward
    ops = dispatcher(plugin_module, binding(
        target=plugin_module.pair, backward=plugin_module.backward_pair,
        setup_context=plugin_module.setup_pair,
    ))
    x = torch.randn(3, dtype=torch.double, requires_grad=True)
    y = torch.randn(3, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, y: ops.plugin_square(x, y, 2), (x, y))
    assert torch.autograd.gradcheck(lambda x, y: ops.plugin_square(x, y, scale=2), (x, y))


def test_explicit_backward_accepts_existing_facade_keywords(plugin_module):
    def forward(x, weight, group_list, *, trans_b=False):
        matrix = weight.t() if trans_b else weight
        return (x @ matrix).detach()

    def setup(ctx, inputs, output):
        x, weight, _group_list, ctx.trans_b = inputs
        ctx.save_for_backward(x, weight)

    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        if ctx.trans_b:
            return grad @ weight, grad.t() @ x, None, None
        return grad @ weight.t(), x.t() @ grad, None, None

    plugin_module.matmul = forward
    plugin_module.matmul_setup = setup
    plugin_module.matmul_backward = backward
    ops = dispatcher(plugin_module, binding(
        op_name="grouped_matmul", target=plugin_module.matmul,
        setup_context=plugin_module.matmul_setup,
        backward=plugin_module.matmul_backward, priority=500,
    ))
    x = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
    weight = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x, weight: ops.grouped_matmul(x, weight, None, trans_b=True), (x, weight)
    )


def test_explicit_backward_rejects_nested_tensor_inputs(plugin_module):
    plugin_module.nested = lambda values: values[0].detach().square()
    ops = dispatcher(plugin_module, binding(
        target=plugin_module.nested, backward=plugin_module.backward,
    ))
    with pytest.raises(TypeError, match="nested tensor"):
        ops.plugin_square([torch.ones(2, requires_grad=True)])


def test_explicit_backward_rejects_nested_outputs(plugin_module):
    plugin_module.nested = lambda x: {"value": x.detach().square()}
    ops = dispatcher(plugin_module, binding(
        target=plugin_module.nested, backward=plugin_module.backward,
    ))
    with pytest.raises(TypeError, match="flat tuple"):
        ops.plugin_square(torch.ones(2, requires_grad=True))


def test_duplicate_plugin_ids_and_references():
    @register_plugin("external")
    class ExternalOps(OpPlugin):
        def get_bindings(self):
            return [binding()]

    consumer = OpPluginConsumer()
    consumer.consume(ExternalOps())
    with pytest.raises(ValueError, match="Duplicate plugin ID"):
        consumer.consume(ExternalOps())


def test_plugin_cannot_override_builtin_impl(plugin_module):
    from torchturbo.ops import OpRegistry, OpSpec

    local = OpRegistry()
    local.register(OpSpec(op_name="plugin_square", impl_name="external::square"))
    plugin_module.plugin = OpPluginSpec(name="external", bindings=[binding()])
    with pytest.raises(ValueError, match="Duplicate op implementation"):
        plugin_dispatcher([plugin_module.plugin], device_runtime=CpuRuntime(), registry=local)


def test_availability_error_keeps_original_cause(plugin_module):
    def broken_probe():
        raise ImportError("ABI failure")

    with pytest.raises(ValueError, match="ABI failure") as error:
        dispatcher(plugin_module, binding(availability=broken_probe))
    assert isinstance(error.value.__cause__, ImportError)


def test_availability_check_is_cached(plugin_module):
    calls = []

    def available():
        calls.append(True)
        return True

    plugin_module.available = available
    ops = dispatcher(plugin_module, binding(availability=plugin_module.available))
    for _ in range(3):
        torch.testing.assert_close(ops.plugin_square(torch.ones(2)), torch.ones(2))
    assert len(calls) == 1


def test_consumer_errors_propagate_in_strict_mode():
    @register_plugin("broken")
    class BrokenOps(OpPlugin):
        def get_bindings(self):
            raise RuntimeError("bad operator configuration")

    manager = PluginManager()
    manager._plugins = [BrokenOps()]
    with pytest.raises(RuntimeError, match="bad operator configuration"):
        manager.try_consume(OpPluginConsumer(), strict=True)


def test_non_operator_plugins_are_ignored():
    from torchturbo.engine.plugins import Plugin

    manager = PluginManager()
    manager._plugins = [Plugin()]
    consumer = OpPluginConsumer()
    manager.try_consume(consumer, strict=True)
    assert consumer.specs == []


def test_shared_loader_supports_multiple_plugins_and_bound_config(tmp_path):
    config = tmp_path / "operator.conf"
    config.write_text("square")
    paths = []
    for name, priority in (("first_ops", 10), ("second_ops", 20)):
        path = tmp_path / f"{name}.py"
        path.write_text(
            "from pathlib import Path\n"
            "from torchturbo.engine.plugins import OpPlugin, register_plugin\n"
            "import torch\n"
            "from torchturbo.ops import OpBinding\n"
            "from torchturbo.runtime import TurboDevice\n"
            f"@register_plugin('{name}')\n"
            "class ExternalOps(OpPlugin):\n"
            "    def get_bindings(self):\n"
            "        return [OpBinding(op_name='plugin_square', "
            f"impl_name='{name}::square', "
            "target={'square': torch.square}[Path(self.config).read_text()], "
            f"devices=(TurboDevice.CPU,), priority={priority})]\n"
        )
        paths.append(f"{path}:{config}")
    manager = PluginManager(paths)
    consumer = OpPluginConsumer()
    manager.try_consume(consumer, strict=True)
    assert [spec.name for spec in consumer.specs] == ["first_ops", "second_ops"]
    ops = plugin_dispatcher(consumer.specs, device_runtime=CpuRuntime(), registry=OpRegistry())
    x = torch.tensor([3.0], requires_grad=True)
    ops.plugin_square(x).sum().backward()
    torch.testing.assert_close(x.grad, 2 * x.detach())
    selected = [candidate.spec.impl_name for candidate in ops._candidate_impl_cache.values()]
    assert selected == ["second_ops::square"]
