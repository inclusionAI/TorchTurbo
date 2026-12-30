"""TorchTurbo lifecycle and parallel input contract for Bailing V3 VL."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import partial
from types import MethodType
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

from torchturbo.engine.config import EngineConfig, ParameterGroup
from torchturbo.engine.optimizers import OptimizerRecipe
from torchturbo.parallel import FSDPParallelPlan
from torchturbo.runtime import get_device_runtime

from ..bailing_hybrid.attention import (
    patch_kda_forward,
    patch_rms_norm,
)
from ..bailing_hybrid.model import BailingV3WeightConverter
from ..base import TurboVLMModel
from ..modules.attention.ulysses import SequenceParallelInputSlicingSpec
from ..registry import register_model
from .configuration_bailing_moe_v3_vl import BailingMoeV3VLConfig
from .modeling_bailing_moe_v3_vl import (
    BailingMoeV3KimiDeltaAttention,
    BailingMoeV3RMSNorm,
    BailingMoeV3VLForConditionalGeneration,
    BailingMoeV3VLModel,
    Qwen3VLMoeVisionRotaryEmbedding,
)

# Keep the native forward before the backbone installs its class-wide RMSNorm patch.
_mtp_norm_forward = BailingMoeV3RMSNorm.forward


def _checkpoint_text_layer(
    checkpoint_fn: Callable, layer: Callable, *inputs: torch.Tensor, **kwargs: Any
) -> tuple:
    """Bind layer kwargs outside the positional-only reentrant checkpoint call."""
    run = partial(layer, **kwargs)
    if torch.is_grad_enabled() and not any(x.requires_grad for x in inputs):
        # The first detached MTP layer needs a grad-bearing input for recomputation.
        anchor = inputs[0].new_zeros((), requires_grad=True)
        return checkpoint_fn(lambda _, *args: run(*args), anchor, *inputs)
    return checkpoint_fn(run, *inputs)


class BailingVLWeightConverter(BailingV3WeightConverter):
    """Convert Bailing experts using the nested language configuration."""

    def __init__(
        self,
        model: nn.Module,
        parallel_context: dict[str, Any],
        model_path: str,
    ) -> None:
        super().__init__(model, parallel_context, model_path)
        self.config = model.config.text_config


@register_model(
    "bailing_moe_v3_vl",
    config_cls=BailingMoeV3VLConfig,
    auto_class=AutoModelForCausalLM,
)
class TurboBailingMoeV3VLForConditionalGeneration(
    TurboVLMModel, BailingMoeV3VLForConditionalGeneration
):
    """Preserve the checkpoint module tree while adding TorchTurbo training."""

    config_class = BailingMoeV3VLConfig
    base_model_prefix = "model"
    vision_tower_module_names = ("model.visual",)
    multi_modal_projector_module_names = ("linear_proj",)

    def __init__(self, config: BailingMoeV3VLConfig) -> None:
        # trust_remote_code may supply the checkpoint's original config class.
        if not isinstance(config, BailingMoeV3VLConfig):
            config = BailingMoeV3VLConfig.from_dict(
                config.to_dict(), attn_implementation=config._attn_implementation
            )
        super().__init__(config)
        # Bailing appends MTP layers to model.layers instead of a standalone mtp module.
        self.mtp_module_names = tuple(
            f"model.layers.{i}"
            for i in range(self.model.config.num_hidden_layers, len(self.model.layers))
        )
        for name in self.mtp_module_names:
            for norm in self.get_submodule(name).children():
                if isinstance(norm, BailingMoeV3RMSNorm):
                    norm.forward = MethodType(_mtp_norm_forward, norm)

    def _set_gradient_checkpointing(
        self,
        enable: bool = True,
        gradient_checkpointing_func: Callable = checkpoint,
        **kwargs: Any,
    ) -> None:
        super()._set_gradient_checkpointing(enable, gradient_checkpointing_func, **kwargs)
        if not enable or not self.mtp_module_names:
            return
        # HF binds checkpoint options in a partial shared with the vision tower.
        fn = self.model._gradient_checkpointing_func
        if isinstance(fn, partial) and fn.keywords.get("use_reentrant", True):
            self.model._gradient_checkpointing_func = partial(_checkpoint_text_layer, fn)

    @classmethod
    @contextmanager
    def init_context(
        cls, config: BailingMoeV3VLConfig, engine_config: EngineConfig
    ) -> Iterator[None]:
        if not engine_config.mtp.enabled:
            config.text_config.num_nextn_predict_layers = 0
        with super().init_context(config, engine_config):
            yield

    @classmethod
    def get_default_parallel_plan(cls) -> FSDPParallelPlan:
        from .parallel_plan import get_parallel_plan

        return get_parallel_plan()

    def get_optimizer_recipe(self, optimizer_name: str) -> OptimizerRecipe:
        if optimizer_name == "muon":
            from .optimizer_recipe import get_muon_recipe

            return get_muon_recipe(self)
        return super().get_optimizer_recipe(optimizer_name)

    def get_parameter_groups(
        self,
    ) -> dict[ParameterGroup, Iterable[tuple[str, nn.Parameter]]]:
        groups = super().get_parameter_groups()
        groups[ParameterGroup.LANGUAGE_MODEL] = (
            (name, parameter)
            for name, parameter in self.named_parameters()
            if name.startswith("lm_head.")
            or (name.startswith("model.") and not name.startswith("model.visual."))
        )
        return groups

    def get_weight_converter(
        self, parallel_context: dict[str, Any], model_path: str
    ) -> BailingVLWeightConverter:
        return BailingVLWeightConverter(self, parallel_context, model_path)

    def get_flops_class(self):
        """Bailing v3 VL flops recipe (text hybrid MLA+KDA + Qwen-style ViT)."""
        from .mfu import BailingMoeV3VLFlops

        return BailingMoeV3VLFlops

    def get_sequence_parallel_input_slicing_spec(self) -> SequenceParallelInputSlicingSpec:
        return SequenceParallelInputSlicingSpec(
            self.model,
            BailingMoeV3VLModel._forward_text,
            forward_name="_forward_text",
            sliced_inputs=(
                ("inputs_embeds", 1),
                ("position_ids", -1),
                ("text_position_ids", -1),
                ("mtp_shifted_input_ids", 1),
            ),
        )

    def on_parallelized(self, parallel_context: dict[str, Any]) -> None:
        sp_info = parallel_context["sp"]
        sp_group = sp_info["sp_group"]
        sp_size = sp_info["sp_size"]
        sp_rank = sp_info["sp_rank"]
        text_config = self.config.text_config
        patch_rms_norm(BailingMoeV3RMSNorm)
        patch_kda_forward(
            BailingMoeV3KimiDeltaAttention, sp_group, sp_size, sp_rank
        )
        # The shared interface records QK-clip observations at any SP size;
        # the vision tower keeps its own subconfig attention implementation.
        self.register_sp_attention_interface(sp_info)

        if sp_size > 1:
            if text_config.num_attention_heads % sp_size:
                raise ValueError(
                    "Bailing VL attention heads must be divisible by sp_size."
                )

    def on_materialized(self) -> None:
        device = get_device_runtime().device
        self.model.rotary_emb._ensure_inv_freq_initialized(device)
        visual_rotary = self.model.visual.rotary_pos_emb
        head_dim = (
            self.config.vision_config.hidden_size // self.config.vision_config.num_heads
        )
        with torch.device(device):
            initialized = Qwen3VLMoeVisionRotaryEmbedding(head_dim // 2)
        visual_rotary.register_buffer(
            "inv_freq", initialized.inv_freq, persistent=False
        )
