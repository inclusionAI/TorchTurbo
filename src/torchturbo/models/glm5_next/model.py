"""TorchTurbo registration and lifecycle hooks for GLM-5.3-Flash."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor

from ...engine.config import EngineConfig, ParameterGroup
from ..modules.attention.ulysses import SequenceParallelInputSlicingSpec
from ..base import TurboVLMModel
from ..registry import register_model
from ..weight_converter import BaseWeightConverter
from .configuration_glm5_next import (
    Glm5NextConfig,
    Glm5NextTextConfig,
    Glm5NextVisionConfig,
)
from .modeling_glm5_next import (
    Glm5NextForConditionalGeneration,
    Glm5NextTextLinearAttention,
    Glm5NextTextAttention,
)


@register_model("glm5_next", config_cls=Glm5NextConfig, auto_class=AutoModelForCausalLM)
class TurboGlm5NextForConditionalGeneration(
    TurboVLMModel, Glm5NextForConditionalGeneration
):
    vision_tower_module_names = ("model.visual",)
    multi_modal_projector_module_names = (
        "model.visual.downsample",
        "model.visual.merger",
    )
    language_model_module_names = ("model.language_model", "lm_head")

    @classmethod
    @contextmanager
    def init_context(
        cls, config: Glm5NextConfig, engine_config: EngineConfig
    ) -> Iterator[None]:
        # GLM5 Next builds only the main decoder layers.
        config.text_config.num_nextn_predict_layers = 0
        with super().init_context(config, engine_config):
            yield

    @property
    def visual(self):
        return self.model.visual

    def get_flops_class(self) -> type:
        """Return the GLM-5.3-Flash decoder and vision FLOP recipe."""
        from .mfu import Glm5NextFlops

        return Glm5NextFlops

    def get_norm(self):
        return self.model.language_model.norm

    def get_parameter_groups(self):
        groups = super().get_parameter_groups()
        groups[ParameterGroup.VISION_TOWER] = (
            (name, parameter)
            for name, parameter in self.model.visual.named_parameters(
                prefix="model.visual"
            )
            if not any(
                name.startswith(prefix + ".")
                for prefix in self.multi_modal_projector_module_names
            )
        )
        return groups

    @classmethod
    def get_default_parallel_plan(cls, **kwargs):
        from .parallel_plan import get_parallel_plan

        return get_parallel_plan(**kwargs)

    def get_weight_converter(
        self, parallel_context: dict[str, Any], model_path: str,
    ) -> BaseWeightConverter:
        converter = super().get_weight_converter(parallel_context, model_path)
        # Expert dimensions are defined by the language model.
        converter.config = self.config.text_config
        return converter

    def get_sequence_parallel_input_slicing_spec(self) -> SequenceParallelInputSlicingSpec:
        from .modeling_glm5_next import Glm5NextTextModel

        # GLM slices hidden states after media fusion and global segment parsing.
        return SequenceParallelInputSlicingSpec(
            self.model.language_model, Glm5NextTextModel.forward, sliced_inputs=(),
        )

    def on_parallelized(self, parallel_context):
        info = parallel_context["sp"]
        language = self.model.language_model
        language.sp_size, language.sp_rank = info["sp_size"], info["sp_rank"]
        for module in language.modules():
            if isinstance(module, (Glm5NextTextLinearAttention, Glm5NextTextAttention)):
                module.sp_group = info["sp_group"]
                module.sp_size, module.sp_rank = info["sp_size"], info["sp_rank"]

        from ...runtime import TurboDevice, get_device_runtime

        if get_device_runtime().turbo_device is TurboDevice.NPU:
            from .npu import patch_model

            patch_model(self)


# Configs and the stable AutoClasses are sufficient; no transformers.models.glm5_next import.
AutoConfig.register("glm5_next_text", Glm5NextTextConfig, exist_ok=True)
AutoConfig.register("glm5_next_vision", Glm5NextVisionConfig, exist_ok=True)
try:
    from transformers import Glm5NextProcessor
except ImportError:
    from .processing_glm5_next import Glm5NextProcessor
AutoProcessor.register(Glm5NextConfig, Glm5NextProcessor, exist_ok=True)
try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    from transformers import AutoModelForVision2Seq as AutoModelForImageTextToText
AutoModelForImageTextToText.register(
    Glm5NextConfig, TurboGlm5NextForConditionalGeneration, exist_ok=True
)
