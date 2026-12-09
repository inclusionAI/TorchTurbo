"""Standalone integration for the validated Qwen3.5 full-training schedules."""
from __future__ import annotations

from contextlib import nullcontext
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any
import json

import torch
import torch.distributed as dist
from accelerate.optimizer import AcceleratedOptimizer
from transformers import TrainerCallback

_ACTIVE: ContextVar = ContextVar("qwen35_full_training_schedule", default=None)
_INSTALLED = False


def validate_training(engine: Any, model: torch.nn.Module, state: Any) -> None:
    from torchturbo.models.modules.moe.experts import GroupedMLP
    from torchturbo.models.modules.moe.moe_layer import MoELayer
    from torchturbo.models.modules.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    from torchturbo.runtime import TurboDevice

    config = engine.config
    if engine.backend.device_runtime.turbo_device != TurboDevice.NPU:
        raise ValueError("The optimized full-training entry requires NPU.")
    if not torch.__version__.startswith("2.11."):
        raise ValueError("The optimizer and FSDP schedules require PyTorch 2.11.")
    ac = config.activation_checkpointing
    if not ac.enabled or not ac.use_reentrant or not config.loss_chunk.enabled or config.mtp.enabled:
        raise ValueError("Use reentrant checkpointing, chunked CE, and no MTP with this entry.")
    if state.global_step != 0:
        raise ValueError("Static expert placement requires a fresh training run.")
    layers = [m for m in model.modules() if isinstance(m, MoELayer)]
    shape = {(m.config.hidden_size, m.config.moe_ffn_hidden_size, m.config.num_moe_experts) for m in layers}
    if len(layers) != 40 or shape != {(2048, 512, 256)}:
        raise ValueError("This standalone schedule is scoped to full Qwen3.5-35B-A3B.")
    if any(not isinstance(m.experts, GroupedMLP) or not isinstance(m.token_dispatcher, MoEAlltoAllTokenDispatcher) for m in layers):
        raise ValueError("Use native full-training experts and the alltoall dispatcher.")
    if any(not (m.experts.fc1_linear.weight.requires_grad and m.experts.fc2_linear.weight.requires_grad) for m in layers):
        raise ValueError("The full-training schedule excludes frozen expert bases and LoRA.")
    if any(m.config.moe_apply_probs_on_input for m in layers):
        raise ValueError("Payload replay requires expert-output probability weighting.")
    quantization = config.quantization
    if quantization.enabled and (quantization.format != "hif8" or not (quantization.dgrad and quantization.wgrad)):
        raise ValueError("Use BF16 or HIF8 with both gradient GEMMs enabled for the fused schedule.")
    if engine.backend.get_sp_info()["sp_size"] < 2:
        raise ValueError("SP1 native receive was not validated; use SP >= 2 for this schedule.")


class FullTrainingSchedule(TrainerCallback):
    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.receivers: Any = None
        self.projections: Any = None
        self.reduction: Any = None
        self.optimizer: Any = None
        self.workspace: Any = None

    def on_train_begin(self, args: Any, state: Any, control: Any, model: Any = None, optimizer: Any = None, **kwargs: Any) -> None:
        validate_training(self.engine, model, state)
        from .async_optimizer_pipeline import AsyncOptimizerPipeline
        from .local_reduction_buffers import LocalReductionBufferSchedule
        from .scheduling_payload_reuse import ProjectionPayloadReuse
        from .selective_payload_replay import SelectivePayloadSchedule
        from .workspace_cache import WorkspaceCacheSchedule

        while isinstance(optimizer, AcceleratedOptimizer):
            if optimizer.scaler is not None:
                raise ValueError("The optimized training entry requires BF16 without GradScaler.")
            optimizer = optimizer.optimizer
        self.workspace = WorkspaceCacheSchedule()
        self.workspace.on_train_begin(args, state, control, optimizer=optimizer)
        self.reduction = LocalReductionBufferSchedule()
        self.reduction.install(model)
        self.projections = ProjectionPayloadReuse()
        self.projections.install(model)
        self.receivers = SelectivePayloadSchedule(1)
        groups = self.receivers.install(model)
        if len(groups) != 40:
            raise ValueError("The fused schedule could not cover every Qwen3.5 expert layer.")
        from . import placement_runtime

        if dist.get_world_size() == 4 and self.engine.backend.get_ep_info()["ep_size"] == 4:
            plan = json.loads(Path(__file__).with_name("qwen3_5_35b_ep4_placement.json").read_text())
            placement_runtime.apply_model_placement(model, plan)
            torch.npu.synchronize()
            torch.npu.empty_cache()
        self.optimizer = AsyncOptimizerPipeline(model, optimizer)
        if not self.optimizer.install():
            raise ValueError("Use native AdamW with optimizer CPU offload and a positive workspace fraction.")

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.workspace.on_pre_optimizer_step(args, state, control, **kwargs)

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        torch.npu.reset_peak_memory_stats()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.optimizer.pending is not None and state.global_step >= state.max_steps:
            self.optimizer.join()
        print(json.dumps(dict(step=state.global_step, rank=dist.get_rank(),
                              peak_allocated_bytes=torch.npu.max_memory_allocated(),
                              peak_reserved_bytes=torch.npu.max_memory_reserved())), flush=True)

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.remove()

    def remove(self) -> None:
        if self.optimizer is not None:
            self.optimizer.remove()
            self.optimizer = None
        if self.projections is not None:
            self.projections.remove()
            self.projections = None
        if self.receivers is not None:
            self.receivers.remove()
            self.receivers = None
        if self.reduction is not None:
            self.reduction.remove()
            self.reduction = None


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    import torchturbo.quantization.modules as conversions
    from torchturbo.adapters.msswift import engine_registry
    from torchturbo.adapters.msswift.trainer import TurboTrainerMixin
    from .hif8_weight_all_gather import install_protocol, wrap_quantized_model
    from .batched_weight_statistics import install_batched_statistics
    from .lp_ag_receiver_bridge import install_receiver_bridge

    install_protocol()
    install_batched_statistics()
    install_receiver_bridge()
    from .native_receiver_fusion import install_native_receiver_fusion
    from .native_communication_mode import install as install_communication_mode
    from .loss_row_selection import install_loss_row_selection
    from .placement_runtime import install_dispatch_mapping

    install_native_receiver_fusion()
    install_communication_mode()
    install_loss_row_selection()
    install_dispatch_mapping()
    original_convert = conversions.apply_quantization

    @wraps(original_convert)
    def convert(model: torch.nn.Module, config: Any, **options: Any) -> int:
        if config.enabled and (config.format != "hif8" or not (config.dgrad and config.wgrad)):
            raise ValueError("The fused full-training entry supports BF16 or HIF8 with dgrad/wgrad enabled.")
        count = original_convert(model, config, **options)
        if config.enabled:
            wrap_quantized_model(model)
        return count

    conversions.apply_quantization = convert
    original_training_step = TurboTrainerMixin.training_step

    @wraps(original_training_step)
    def training_step(self: Any, model: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
        schedule = _ACTIVE.get()
        if schedule is None or schedule.receivers is None:
            return original_training_step(self, model, inputs, *args, **kwargs)
        schedule.receivers.cache.source_token_cap = max(
            schedule.receivers.cache.source_token_cap, inputs["input_ids"].numel())
        scope = schedule.optimizer.calibration_scope(model) if schedule.engine.config.quantization.enabled else nullcontext()
        with scope, schedule.receivers.cache.scope():
            return original_training_step(self, model, inputs, *args, **kwargs)

    TurboTrainerMixin.training_step = training_step
    original_train = TurboTrainerMixin.train

    @wraps(original_train)
    def train(self: Any, *args: Any, **kwargs: Any) -> Any:
        schedule = FullTrainingSchedule(engine_registry.get_engine())
        self.add_callback(schedule)
        token = _ACTIVE.set(schedule)
        try:
            return original_train(self, *args, **kwargs)
        finally:
            schedule.remove()
            _ACTIVE.reset(token)
            self.remove_callback(schedule)

    TurboTrainerMixin.train = train

    def skip_checkpoint(self: Any, *args: Any, **kwargs: Any) -> None:
        return None

    TurboTrainerMixin._save_checkpoint = skip_checkpoint
    TurboTrainerMixin.save_model = skip_checkpoint
    _INSTALLED = True
