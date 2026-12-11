"""Experimental FSDP optimizer/next-forward overlap using native AdamW math."""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from itertools import groupby
from types import MethodType
import threading
import time
from typing import Any, Iterator

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from torchturbo.engine.backends.fsdp2.optimizers.adamw import AdamWSwapMixin
from torchao_npu.features.distributed.pre_quant_weight import PreQuantWeight
from . import batched_weight_statistics as statistics
from . import hif8_weight_all_gather as protocol
from .workspace_pipeline import install_pipeline, remove_pipeline

_PARAMETER_OWNERS: dict[int, tuple[Any, int]] = {}
_PRIVATE_GROUPS: dict[tuple[int, ...], Any] = {}
_GROUP_OWNERS: dict[int, tuple[Any, int]] = {}
_INPUTS_INSTALLED = False


def local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def private_group(mesh: Any) -> Any:
    if mesh is None or mesh.size() == 1:
        return None
    native = mesh.get_group()
    ranks = tuple(dist.get_process_group_ranks(native))
    if ranks not in _PRIVATE_GROUPS:
        _PRIVATE_GROUPS[ranks] = dist.new_group(
            ranks=list(ranks), backend="hccl", use_local_synchronization=True)
    return _PRIVATE_GROUPS[ranks]


def install_input_readiness() -> None:
    global _INPUTS_INSTALLED
    if _INPUTS_INSTALLED:
        return
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives as collectives
    previous = collectives._get_param_all_gather_inputs

    @wraps(previous)
    def inputs(parameters: Any) -> Any:
        parameters = list(parameters)
        visited = set()
        for parameter in parameters:
            owner = _PARAMETER_OWNERS.get(id(parameter.sharded_param))
            if owner is None:
                continue
            actor, index = owner
            key = (id(actor.pending), index)
            if key not in visited:
                visited.add(key)
                actor.before_weight_read(index)
        return previous(parameters)

    collectives._get_param_all_gather_inputs = inputs
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
    previous_wait = FSDPParamGroup.wait_for_unshard

    @wraps(previous_wait)
    def wait_for_unshard(group: Any) -> Any:
        owner = _GROUP_OWNERS.get(id(group))
        if owner is not None:
            actor, index = owner
            actor.before_weight_read(index)
        return previous_wait(group)

    FSDPParamGroup.wait_for_unshard = wait_for_unshard
    _INPUTS_INSTALLED = True


@dataclass
class Unit:
    name: str
    native_group: Any
    parameters: list[Any]
    optimizer_parameters: list[torch.Tensor]
    statistics_groups: list[tuple[Any, torch.dtype, torch.device, list[Any]]]


class OwnedStreamRuntime:
    def __init__(self, original: Any, streams: list[Any]) -> None:
        self.original = original
        self.streams = streams

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)

    def synchronize(self) -> None:
        for stream in self.streams:
            stream.synchronize()


@dataclass
class UpdateJob:
    actor: Any
    workspace: Any
    gradients: dict[Any, Any]
    groups: dict[Any, dict[str, Any]]
    input_ready: Any
    submitted: list[Any] = field(default_factory=list)
    ready: list[Any] = field(default_factory=list)
    scales: dict[Any, Any] = field(default_factory=dict)
    error: BaseException | None = None
    done: Any = field(default_factory=threading.Event)
    thread: Any = None
    completed_units: int = 0
    readiness_waits: int = 0
    readiness_units: set[int] = field(default_factory=set)
    start_time: float = 0.
    finish_time: float = 0.
    admission_submitted: Any = field(default_factory=threading.Event)
    admission_ready: Any = None
    admission_synchronized: bool = False
    released_gradient_bytes: int = 0
    admission_release_bytes: int = 0
    admission_budget_bytes: int = 0
    runtime_proxy_released: bool = False

    def wait_ready(self, index: int) -> None:
        self.readiness_waits += 1
        self.readiness_units.add(index)
        with torch.profiler.record_function("flow::optimizer_pipeline::weight_readiness"):
            if not self.admission_submitted.wait(timeout=180):
                raise RuntimeError("Optimizer memory admission timed out")
            if self.error is not None:
                raise RuntimeError("Asynchronous optimizer failed") from self.error
            if not self.admission_synchronized:
                # Reclaim consumed gradient storage before allocating the next forward.
                self.admission_ready.synchronize()
                self.admission_synchronized = True
            if not self.submitted[index].wait(timeout=180):
                raise RuntimeError("Optimizer bucket readiness timed out")
            if self.error is not None:
                raise RuntimeError("Asynchronous optimizer failed") from self.error
            torch.npu.current_stream(self.actor.device).wait_event(self.ready[index])

    def calibrate(self, unit: Unit) -> None:
        for group, dtype, device, entries in unit.statistics_groups:
            with torch.autocast(device_type="npu", enabled=False):
                maxima = torch.stack([
                    statistics.maximum_after_cast(source) for _, source in entries])
                if group is not None:
                    dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=group)
                    statistics.COUNTERS["max_all_reduce_calls"] += 1
                    statistics.COUNTERS["max_all_reduce_elements"] += len(entries)
                working = torch.bfloat16 if dtype == torch.float32 else dtype
                scales = torch.where(
                    maxima == 0, protocol.zero_scale(device, working), maxima / 15.)
                ready = torch.npu.Event()
                ready.record(torch.npu.current_stream(self.actor.device))
                for index, (quantizer, _) in enumerate(entries):
                    self.scales[quantizer] = (scales[index:index + 1], ready)
                statistics.COUNTERS["global_groups"] += 1
                statistics.COUNTERS["global_parameters"] += len(entries)

    def run(self) -> None:
        self.start_time = time.perf_counter()
        actor = self.actor
        optimizer = actor.optimizer
        proxy = None
        try:
            torch.npu.set_device(actor.device)
            # Optimizer.__getstate__ intentionally omits runtime/stream attributes.
            # Preserve the live state references without invoking serialization.
            proxy = object.__new__(type(optimizer))
            proxy.__dict__.update(vars(optimizer))
            for name, value in vars(optimizer).items():
                if isinstance(value, MethodType) and value.__self__ is optimizer:
                    setattr(proxy, name, MethodType(value.__func__, proxy))
            proxy.workspace = self.workspace
            streams = [actor.stream, proxy._workspace_pipeline_h2d,
                       proxy._workspace_pipeline_d2h]
            if actor.statistics_stream is not None:
                streams.append(actor.statistics_stream)
            proxy.device_runtime = OwnedStreamRuntime(optimizer.device_runtime, streams)
            job = self

            unit_for_parameter = {
                parameter: index for index, unit in enumerate(actor.units)
                for parameter in unit.optimizer_parameters}
            remaining = [
                sum(parameter in self.gradients for parameter in unit.optimizer_parameters)
                for unit in actor.units]
            publish_index = 0
            started_units = set()
            total_gradient_bytes = sum(
                local(gradient).numel() * local(gradient).element_size()
                for gradient in self.gradients.values())
            self.admission_budget_bytes = (
                0 if actor.force else min(self.workspace.capacity_bytes, total_gradient_bytes))

            def maybe_admit() -> None:
                if (not job.admission_submitted.is_set()
                        and job.released_gradient_bytes >= job.admission_budget_bytes):
                    event = torch.npu.Event()
                    event.record(actor.stream)
                    job.admission_ready = event
                    job.admission_release_bytes = job.released_gradient_bytes
                    job.admission_submitted.set()

            def publish_ready() -> None:
                nonlocal publish_index
                while publish_index < len(actor.units) and remaining[publish_index] == 0:
                    unit = actor.units[publish_index]
                    event = torch.npu.Event()
                    with torch.profiler.record_function(
                            "flow::optimizer_pipeline::calibrate::" + unit.name):
                        if unit.statistics_groups:
                            updated = torch.npu.Event()
                            updated.record(actor.stream)
                            with torch.npu.stream(actor.statistics_stream):
                                actor.statistics_stream.wait_event(updated)
                                job.calibrate(unit)
                                event.record(actor.statistics_stream)
                        else:
                            event.record(actor.stream)
                    job.ready[publish_index] = event
                    job.submitted[publish_index].set()
                    job.completed_units += 1
                    publish_index += 1
                maybe_admit()

            def captured_entries(this: Any, entries: Any) -> None:
                for _, batch in groupby(entries, key=lambda entry: id(entry[1])):
                    batch = list(batch)
                    for parameter, _, _ in batch:
                        index = unit_for_parameter[parameter]
                        if index not in started_units:
                            if actor.test_update_delay:
                                time.sleep(actor.test_update_delay)
                            started_units.add(index)
                    parameters = [local(parameter) for parameter, _, _ in batch]
                    gradients = [local(job.gradients[parameter])
                                 for parameter, _, _ in batch]
                    this._run_adamw(
                        parameters, gradients, [state for _, _, state in batch],
                        [this.param_to_step_map[parameter] for parameter, _, _ in batch],
                        batch[0][1])
                    del gradients
                    for parameter, _, _ in batch:
                        gradient = job.gradients.pop(parameter)
                        raw_gradient = local(gradient)
                        job.released_gradient_bytes += (
                            raw_gradient.numel() * raw_gradient.element_size())
                        remaining[unit_for_parameter[parameter]] -= 1
                        del gradient, raw_gradient
                    publish_ready()

            proxy._step_device_entries = MethodType(captured_entries, proxy)
            if actor.force:
                # Force distinct unit updates in correctness tests so later units
                # remain pending while the first unit begins its probe forward.
                previous_stage = proxy._stage_workspace_batch

                def test_stage(this: Any, pairs: Any, index: int) -> Any:
                    unit_index = unit_for_parameter[pairs[index][0]]
                    stop = index
                    while (stop < len(pairs)
                           and unit_for_parameter[pairs[stop][0]] == unit_index):
                        stop += 1
                    entries, following = previous_stage(pairs[index:stop], 0)
                    return entries, index + following

                proxy._stage_workspace_batch = MethodType(test_stage, proxy)
            with torch.no_grad(), torch.npu.stream(actor.stream):
                actor.stream.wait_event(self.input_ready)
                for gradient in self.gradients.values():
                    local(gradient).record_stream(actor.stream)
                storage = self.workspace._require_storage()
                for stream in streams:
                    storage.record_stream(stream)
                publish_ready()
                pairs = [
                    (parameter, self.groups[parameter])
                    for unit in actor.units for parameter in unit.optimizer_parameters
                    if parameter in self.gradients]
                with torch.profiler.record_function("flow::optimizer_pipeline::update_all_units"):
                    proxy._step_on_device_workspace(pairs)
                publish_ready()
                if self.completed_units != len(actor.units):
                    raise RuntimeError("Optimizer did not publish every FSDP unit")
                if not self.admission_submitted.is_set():
                    raise RuntimeError("Optimizer did not satisfy its gradient-release budget")
                proxy.device_runtime.synchronize()
            self.gradients.clear()
        except BaseException as error:
            self.error = error
        finally:
            if proxy is not None:
                # Bound methods on the cloned optimizer otherwise retain its slab.
                # All successful updates have drained the owned streams above.
                proxy.workspace = None
                proxy.__dict__.clear()
                self.runtime_proxy_released = True
            self.finish_time = time.perf_counter()
            self.admission_submitted.set()
            for event in self.submitted:
                event.set()
            self.done.set()


class AsyncOptimizerPipeline:
    """Runner-local opt-in prototype; native fallback is retained."""

    def __init__(self, model: torch.nn.Module, optimizer: Any,
                 force: bool = False) -> None:
        self.model = model
        self.optimizer = optimizer
        self.force = force
        self.enabled = False
        self.units: list[Unit] = []
        self.pending: UpdateJob | None = None
        self.records: list[dict[str, Any]] = []
        self.hook: Any = None
        self.installed_pipeline = False
        self.original_step: Any = None
        self.original_state_dict: Any = None
        self.original_load_state_dict: Any = None
        self.registered_parameters: list[int] = []
        self.stream: Any = None
        self.statistics_stream: Any = None
        self.device: Any = None
        self.test_update_delay = 0.

    def install(self) -> bool:
        optimizer = self.optimizer
        if not isinstance(optimizer, AdamWSwapMixin):
            return False
        if optimizer.optimizer_memory_fraction <= 0:
            return False
        parameters = [parameter for group in optimizer.param_groups
                      for parameter in group["params"]]
        if len({id(parameter) for parameter in parameters}) != len(parameters):
            return False
        if not parameters or any(local(parameter).device.type != "npu"
                                 for parameter in parameters):
            return False
        self.device = local(parameters[0]).device
        optimizer_ids = {id(parameter): parameter for parameter in parameters}
        covered = set()
        seen = set()
        for name, module in self.model.named_modules():
            if not isinstance(module, FSDPModule):
                continue
            group = module._get_fsdp_state()._fsdp_param_group
            if group is None or id(group) in seen:
                continue
            seen.add(id(group))
            native_parameters = list(group.fsdp_params)
            selected = [optimizer_ids[id(parameter.sharded_param)]
                        for parameter in native_parameters
                        if id(parameter.sharded_param) in optimizer_ids]
            grouped = {}
            for parameter in native_parameters:
                tensor = parameter._sharded_local_tensor
                if (not isinstance(tensor, PreQuantWeight)
                        or not isinstance(tensor._quantizer, protocol.HiFloat8WeightQuantizer)):
                    continue
                source = tensor._tensor
                mesh = parameter.shard_mesh_from_root
                if mesh is None or mesh.size()==1:
                    continue
                key = (private_group(mesh), source.dtype, source.device)
                grouped.setdefault(key, []).append((tensor._quantizer, source))
            if not selected and not grouped:
                continue
            self.units.append(Unit(
                name or "<root>", group, native_parameters, selected,
                [(key[0], key[1], key[2], values) for key, values in grouped.items()]))
            covered.update(id(parameter) for parameter in selected)
        if covered != set(optimizer_ids):
            return False
        if not self.force and len(self.units) < 2:
            return False
        self.stream = torch.npu.Stream(device=self.device)
        if any(unit.statistics_groups for unit in self.units):
            self.statistics_stream = torch.npu.Stream(device=self.device)
        if not hasattr(optimizer, "_workspace_pipeline_h2d"):
            install_pipeline(optimizer)
            self.installed_pipeline = True
        install_input_readiness()
        for index, unit in enumerate(self.units):
            _GROUP_OWNERS[id(unit.native_group)] = (self, index)
            for parameter in unit.parameters:
                identity = id(parameter.sharded_param)
                _PARAMETER_OWNERS[identity] = (self, index)
                self.registered_parameters.append(identity)
        self.original_step = optimizer.step
        self.original_state_dict = optimizer.state_dict
        self.original_load_state_dict = optimizer.load_state_dict
        actor = self

        def step(this: Any, closure: Any = None) -> Any:
            if closure is not None:
                actor.join()
                return actor.original_step(closure)
            this._opt_called = True
            return actor.start()

        step._wrapped_by_lr_sched = True
        optimizer.step = MethodType(step, optimizer)

        def state_dict(this: Any, *args: Any, **kwargs: Any) -> Any:
            actor.join()
            return actor.original_state_dict(*args, **kwargs)

        def load_state_dict(this: Any, *args: Any, **kwargs: Any) -> Any:
            actor.join()
            return actor.original_load_state_dict(*args, **kwargs)

        optimizer.state_dict = MethodType(state_dict, optimizer)
        optimizer.load_state_dict = MethodType(load_state_dict, optimizer)
        self.hook = self.model.register_forward_hook(lambda *_: self.join())
        self.enabled = True
        return True

    @torch.no_grad()
    def start(self) -> Any:
        self.join()
        optimizer = self.optimizer
        pairs = [(parameter, group) for group in optimizer.param_groups
                 for parameter in group["params"] if parameter.grad is not None]
        if not pairs:
            return None
        workspace = optimizer._acquire_workspace()
        if workspace is None:
            raise RuntimeError("Native optimizer workspace is unavailable")
        optimizer._ensure_workspace_capacity(pairs)
        optimizer.workspace = None
        gradients = {parameter: parameter.grad for parameter, _ in pairs}
        snapshots = {id(group): dict(group) for _, group in pairs}
        groups = {parameter: snapshots[id(group)] for parameter, group in pairs}
        ready = torch.npu.Event()
        ready.record(torch.npu.current_stream(self.device))
        job = UpdateJob(
            self, workspace, gradients, groups, ready,
            submitted=[threading.Event() for _ in self.units],
            ready=[None for _ in self.units])
        self.pending = job
        job.thread = threading.Thread(
            target=job.run, name="native-adamw-forward-pipeline", daemon=True)
        job.thread.start()
        return None

    def before_weight_read(self, index: int) -> None:
        """Guard pending updates and audit consumers after the root join."""
        if self.pending is not None:
            self.pending.wait_ready(index)
        elif self.records:
            record = self.records[-1]
            if not record["all_update_streams_drained"]:
                raise RuntimeError("Post-join consumer observed an undrained update")
            if index not in record["post_join_readiness_units"]:
                record["post_join_readiness_units"].append(index)
                record["post_join_readiness_units"].sort()

    def join(self) -> None:
        job = self.pending
        if job is None:
            return
        if not job.done.wait(timeout=180):
            raise RuntimeError("Asynchronous optimizer completion timed out")
        job.thread.join()
        if job.error is not None:
            raise RuntimeError("Asynchronous optimizer failed") from job.error
        self.records.append(dict(
            units=len(self.units), completed_units=job.completed_units,
            readiness_waits=job.readiness_waits,
            readiness_units=sorted(job.readiness_units),
            post_join_readiness_units=[],
            all_update_streams_drained=True,
            runtime_proxy_released=job.runtime_proxy_released,
            statistics_stream_isolated=self.statistics_stream is not None,
            admission_budget_bytes=job.admission_budget_bytes,
            admission_release_bytes=job.admission_release_bytes,
            seconds=job.finish_time - job.start_time,
            gradient_references_remaining=len(job.gradients),
            native_adamw_math=True))
        del self.records[:-16]
        self.pending = None
        job.workspace = None

    @contextmanager
    def calibration_scope(self, model: Any) -> Iterator[None]:
        job = self.pending
        if job is None:
            with statistics.calibration_scope(model):
                yield
            return
        if statistics._CALIBRATION_CACHE is not None:
            raise RuntimeError("Nested pending-optimizer calibration is unsupported")
        statistics._CALIBRATION_CACHE = job.scales
        try:
            yield
        finally:
            statistics._CALIBRATION_CACHE = None

    def remove(self) -> None:
        self.join()
        if self.enabled:
            self.optimizer.step = self.original_step
            self.optimizer.state_dict = self.original_state_dict
            self.optimizer.load_state_dict = self.original_load_state_dict
            self.enabled = False
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        for identity in self.registered_parameters:
            _PARAMETER_OWNERS.pop(identity, None)
        self.registered_parameters.clear()
        for unit in self.units:
            _GROUP_OWNERS.pop(id(unit.native_group), None)
        if self.installed_pipeline:
            remove_pipeline(self.optimizer)
            self.installed_pipeline = False
