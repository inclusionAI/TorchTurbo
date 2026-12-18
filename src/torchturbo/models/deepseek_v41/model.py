"""TorchTurbo integration for DeepSeek V4.1 text SFT."""

from __future__ import annotations

import os
from collections.abc import Callable, Collection
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Iterator

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from ...engine.args import string_to_bool
from ...engine.checkpoint.distributed import collective_check, rank_zero_call
from ...engine.config import EngineConfig, MixedPrecisionPolicy
from ...engine.backends.fsdp2.config import CPUOffloadMode
from ...engine.metrics.flops import BaseModelFlops
from ...logging import get_logger
from ...ops import OpPolicy
from ...parallel import FSDPParallelPlan
from ...runtime import TurboDevice, get_device_runtime
from ..base import TurboModel
from ..registry import register_model
from ..weight_converter import BaseWeightConverter, StreamedHFParameter
from .configuration_deepseek_v41 import DeepseekV41Config, DeepseekV41TextConfig
from .engram.optimizer import HostEngramAdamW, HostEngramOptimizer
from .engram.host_embedding import FrozenHostEmbedding, TrainableHostEmbedding, engine_trainable_host_engram
from .modeling_deepseek_v41 import DeepseekV41ForCausalLM
from .packed_metadata import PackedAttentionMetadata
from .parallel_plan import get_parallel_plan

if TYPE_CHECKING:
    from ..modules.attention.ulysses import SequenceParallelInputSlicingSpec
    from .npu import NpuFusionPlan


_host_engram_plan = ContextVar("deepseek_v41_host_engram_plan", default=False)
_npu_fusion_plan: ContextVar[NpuFusionPlan | None] = ContextVar("deepseek_v41_npu_fusion_plan", default=None)
logger = get_logger(__name__)


def _apply_sft_overrides(text: DeepseekV41TextConfig) -> None:
    """Apply explicit text settings before either framework builds the parallel plan."""
    if "DSV41_ENGRAM_HOST_OFFLOAD" in os.environ:
        text.engram_host_offload = string_to_bool(os.environ["DSV41_ENGRAM_HOST_OFFLOAD"])
    if "DSV41_TRAIN_ENGRAM" in os.environ:
        text.train_engram = string_to_bool(os.environ["DSV41_TRAIN_ENGRAM"])
    if "DSV41_INDEXER_KL_LOSS_COEFF" in os.environ:
        text.indexer_kl_loss_coeff = float(os.environ["DSV41_INDEXER_KL_LOSS_COEFF"])
    logger.info_rank0(
        "DeepSeek V4.1 engram_host_offload=%s train_engram=%s indexer_kl_loss_coeff=%s",
        text.engram_host_offload, text.train_engram, text.indexer_kl_loss_coeff,
    )


def supervised_queries(labels: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
    """Apply next-token supervision without crossing packed sample boundaries."""
    current, following = segments[:, :-1], segments[:, 1:]
    supervised = (current == following) & (following > 0) & (labels[:, 1:] != -100)
    return torch.nn.functional.pad(supervised, (0, 1), value=False)


def validate_indexer_kl_startup(
    config: "DeepseekV41TextConfig", enabled: Collection[str],
) -> None:
    """Keep all ranks on the same side of the start-of-training dependency checks."""
    reference_coefficient = rank_zero_call(lambda: config.indexer_kl_loss_coeff)

    def validate():
        config.validate_indexer_kl_coefficient()
        if config.indexer_kl_loss_coeff != reference_coefficient:
            raise ValueError("DeepSeek V4.1 requires the same indexer_kl_loss_coeff on all ranks.")
        if reference_coefficient:
            from .npu import check_indexer_kl_config, load_indexer_kl_kernels

            check_indexer_kl_config(config, enabled)
            load_indexer_kl_kernels()

    collective_check(validate)


class DeepseekV41WeightConverter(BaseWeightConverter):
    """Map TorchTurbo expert and router names to the flat HF checkpoint."""

    def __init__(
        self, model: TurboDeepseekV41ForCausalLM, parallel_context: dict[str, Any], model_path: str,
    ) -> None:
        super().__init__(model, parallel_context, model_path)
        self.config = model.config.text_config
        self._streamed_engram = {}
        if self.config.engram_host_offload:
            model.engram_hash.build(get_device_runtime().device, model_path)
            for name, module in model.named_modules():
                if isinstance(module, FrozenHostEmbedding):
                    module.hash_fingerprint = model.engram_hash.hash_fingerprint
                    fqn = f"{name}.weight"
                    self._streamed_engram[fqn] = StreamedHFParameter(
                        self.to_hf_name(fqn), module.num_embeddings * module.weight.size(1) * module.weight.element_size(),
                        module.load_hf_rows, module.save_hf_rows,
                    )
            if len(self._streamed_engram) != len(self.config.engram_layer_ids):
                raise RuntimeError("The FSDP plan must replace every configured host Engram table.")

    def get_streamed_hf_parameters(self) -> dict[str, StreamedHFParameter]:
        return self._streamed_engram

    def get_expert_gate_name(self) -> str:
        return "w1"

    def get_expert_up_name(self) -> str:
        return "w3"

    def get_expert_down_name(self) -> str:
        return "w2"

    def get_hf_expert_mlp_name(self) -> str:
        return "ffn"

    def get_hf_gate_bias_name(self) -> str:
        return "gate.bias"


@register_model(
    "deepseek_v41", config_cls=DeepseekV41Config, auto_class=AutoModelForCausalLM
)
class TurboDeepseekV41ForCausalLM(TurboModel, DeepseekV41ForCausalLM):
    _host_engram_optimizer: HostEngramOptimizer | None = None

    @classmethod
    @contextmanager
    def init_context(cls, config: DeepseekV41Config, engine_config: EngineConfig) -> Iterator[None]:
        text = config.text_config
        if engine_config.mtp.enabled:
            raise NotImplementedError("DeepSeek V4.1 Native training supports the text backbone only.")
        num_decoder_layers = text.num_hidden_layers
        num_mtp_layers = text.num_nextn_predict_layers
        num_ratios = len(text.compress_ratios)
        if num_ratios != num_decoder_layers:
            if num_ratios != num_decoder_layers + num_mtp_layers:
                raise ValueError(
                    f"compress_ratios has {num_ratios} entries for {num_decoder_layers} decoder "
                    f"layers and {num_mtp_layers} MTP layers. Expected one entry per decoder "
                    "layer, optionally followed by one per MTP layer."
                )
            # Source checkpoints may append MTP ratios before base init strips MTP.
            text.compress_ratios = text.compress_ratios[:num_decoder_layers]

        _apply_sft_overrides(text)
        if text.train_engram:
            if not text.engram_host_offload:
                raise ValueError("train_engram requires engram_host_offload.")
            if engine_config.optimizer.name is not None:
                raise ValueError("Trainable Host Engram requires an AdamW optimizer.")
            if engine_config.mixed_precision is not MixedPrecisionPolicy.BF16:
                raise ValueError("Trainable Host Engram requires BF16 Engine mixed precision.")
        if text.engram_host_offload:
            if not text.engram_layer_ids:
                raise ValueError("engram_host_offload requires configured Engram layers.")
            offload = engine_config.backend_config.cpu_offload
            if offload.enabled and offload.mode is CPUOffloadMode.FULL:
                raise ValueError("Frozen Host Engram is incompatible with full FSDP CPU offload.")
        fusion_plan = None
        if engine_config.ops.policy is OpPolicy.AUTO and get_device_runtime().turbo_device is TurboDevice.NPU:
            from .npu import resolve_fused_ops

            fusion_plan = resolve_fused_ops(text, engine_config)
            logger.info_rank0("DeepSeek V4.1 NPU fusions: %s", list(fusion_plan.enabled))
        fused_ops = fusion_plan.enabled if fusion_plan is not None else ()
        validate_indexer_kl_startup(text, fused_ops)
        if engine_config.parallel_plan is not None:
            if engine_config.parallel_plan.sp_size != 1 and "sparse_attention" not in fused_ops:
                raise NotImplementedError("DeepSeek V4.1 Native training requires SP=1.")
        ac_config = engine_config.activation_checkpointing
        if ac_config.enabled and ac_config.use_reentrant:
            raise NotImplementedError("DeepSeek V4.1 requires non-reentrant activation checkpointing.")
        with super().init_context(config, engine_config):
            config._attn_implementation = "eager"
            state = cls._force_config_dtype_float32(config.text_config)
            plan_token = _host_engram_plan.set(text.engram_host_offload)
            fusion_token = _npu_fusion_plan.set(fusion_plan)
            train_token = engine_trainable_host_engram.set(text.train_engram)
            try:
                yield
            finally:
                engine_trainable_host_engram.reset(train_token)
                _npu_fusion_plan.reset(fusion_token)
                _host_engram_plan.reset(plan_token)
                cls._restore_config_dtype(config.text_config, state)

    @classmethod
    def get_default_parallel_plan(cls, **kwargs: Any) -> FSDPParallelPlan:
        return get_parallel_plan(engram_host_offload=_host_engram_plan.get())

    def on_parallelized(self, parallel_context: dict[str, Any]) -> None:
        from torch.distributed.fsdp import FSDPModule, register_fsdp_forward_method

        self._host_engram_optimizer = None

        # Shared KV is published before the layer's checkpointed forward.
        for layer in self.layers:
            if layer.is_kv_source and isinstance(layer, FSDPModule):
                register_fsdp_forward_method(layer, "publish_shared")
        fusion_plan = _npu_fusion_plan.get()
        if fusion_plan is not None and fusion_plan.enabled:
            from .npu import install_fused_ops, install_sequence_parallel

            install_fused_ops(self, fusion_plan.enabled)
            if "sparse_attention" in fusion_plan.enabled:
                install_sequence_parallel(self, parallel_context["sp"], fusion_plan)

    def on_materialized(self) -> None:
        for module in self.modules():
            if isinstance(module, FrozenHostEmbedding) and not module.hf_rows_loaded:
                raise RuntimeError("Host Engram requires its BF16 source checkpoint rows.")
        self._freeze_fixed_parameters()

    def _trainable_host_tables(self) -> dict[str, TrainableHostEmbedding]:
        if not self.config.text_config.train_engram:
            return {}
        return {
            f"{name}.weight": module for name, module in self.named_modules()
            if isinstance(module, TrainableHostEmbedding) and module.weight.requires_grad
        }

    def get_externally_optimized_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(table.weight for table in self._trainable_host_tables().values())

    def get_external_gradient_controller(self) -> HostEngramOptimizer | None:
        tables = self._trainable_host_tables()
        if not tables:
            return None
        if self._host_engram_optimizer is None:
            # The FSDP plan puts routed experts on the replica mesh for the
            # same EP coordinate that owns each Host Engram slice.
            edp = self.layers[0].ffn.experts.fc1_linear.weight.device_mesh.get_group("edp")
            self._host_engram_optimizer = HostEngramOptimizer(tables, edp, get_device_runtime().device)
        return self._host_engram_optimizer

    def wrap_external_optimizer(
        self, optimizer: torch.optim.Optimizer, validate_gradients: Callable[[], torch.Tensor],
    ) -> torch.optim.Optimizer:
        controller = self.get_external_gradient_controller()
        if controller is None:
            raise RuntimeError("Trainable Host Engram tables are required to wrap the optimizer.")
        return HostEngramAdamW(optimizer, controller, validate_gradients)

    def validate_checkpoint_save(self) -> None:
        if self._host_engram_optimizer is not None:
            self._host_engram_optimizer.require_usable()

    def validate_optimizer_checkpoint_save(self) -> None:
        super().validate_optimizer_checkpoint_save()
        if self._host_engram_optimizer is not None:
            self._host_engram_optimizer.require_clean()

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        if self._host_engram_optimizer is not None:
            self._host_engram_optimizer.zero_grad()

    def get_weight_converter(
        self, parallel_context: dict[str, Any], model_path: str,
    ) -> DeepseekV41WeightConverter:
        if self.engram_hash is not None:
            self.config._name_or_path = model_path
        return DeepseekV41WeightConverter(self, parallel_context, model_path)

    def get_lm_head(self) -> nn.Module:
        return self.head

    def get_norm(self) -> nn.Module:
        return self.norm

    def get_flops_class(self) -> type[BaseModelFlops]:
        from .mfu import DeepseekV41Flops

        return DeepseekV41Flops

    def get_sequence_parallel_input_slicing_spec(self) -> SequenceParallelInputSlicingSpec:
        """Keep boundary metadata global and slice aligned token inputs."""
        from ..modules.attention.ulysses import SequencePadding

        spec = super().get_sequence_parallel_input_slicing_spec()
        sliced_inputs = (*spec.sliced_inputs, ("inputs_embeds", 1))
        padded_inputs = (*spec.padded_inputs, ("attention_mask", SequencePadding.ZERO))
        if self.config.text_config.indexer_kl_loss_coeff:
            sliced_inputs = (*sliced_inputs, ("sft_kl_supervised", -1))
            padded_inputs = (*padded_inputs, ("sft_kl_supervised", SequencePadding.ZERO))
        return replace(
            spec,
            sliced_inputs=sliced_inputs,
            padded_inputs=padded_inputs,
        )

    def on_prepare_inputs(
        self,
        inputs: dict[str, Any],
        *,
        source_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prepared = dict(super().on_prepare_inputs(inputs, source_inputs=source_inputs))
        input_ids = prepared["input_ids"]
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Packed DeepSeek V4.1 inputs must have one token row.")
        cu_q = prepared["cu_seq_lens_q"]
        cu_k = prepared.get("cu_seq_lens_k")
        if any(
            not isinstance(cu, torch.Tensor)
            or cu.ndim != 1
            or cu.numel() < 2
            or cu.dtype != torch.int32
            for cu in (cu_q, cu_k)
        ):
            raise ValueError("Packed query/key boundaries must be one-dimensional int32 tensors.")
        if cu_q.device != cu_k.device or not torch.equal(cu_q, cu_k):
            raise ValueError("Packed text SFT requires identical query/key boundaries.")
        width = input_ids.shape[-1]
        cu_q = cu_q.to(input_ids.device)
        metadata = PackedAttentionMetadata.from_boundaries(cu_q, width)
        max_length = int(cu_q.diff().max())
        if any(prepared.get(key) != max_length for key in ("max_length_q", "max_length_k")):
            raise ValueError("Packed maximum query/key length must match the longest sample.")
        prepared["cu_seq_lens_q"] = prepared["cu_seq_lens_k"] = cu_q
        segments = metadata.segment_ids
        positions = metadata.position_ids
        provided = prepared.get("position_ids")
        if provided is None:
            prepared["position_ids"] = positions
        elif (
            provided.shape != segments.shape
            or provided.device != input_ids.device
            or not torch.equal(provided.masked_fill(segments == 0, 0), positions)
        ):
            raise ValueError("Packed text position IDs must restart at each sample boundary.")
        labels = prepared.get("labels")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("Packed labels must align with input_ids.")
        if self.config.text_config.indexer_kl_loss_coeff:
            if labels is None:
                raise ValueError("Indexer KL requires packed SFT labels.")
            prepared["sft_kl_supervised"] = supervised_queries(labels, segments)
        prepared["attention_mask"] = segments
        return prepared
