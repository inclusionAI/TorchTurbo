from contextlib import nullcontext

from torch import nn
from transformers import PretrainedConfig, PreTrainedModel

from torchturbo.models import TurboVLMModel


class ExampleConfig(PretrainedConfig):
    model_type = "example_vlm"


class ExampleModel(TurboVLMModel, PreTrainedModel):
    config_class = ExampleConfig

    def __init__(self, config):
        super().__init__(config)
        self.projection = nn.Linear(2, 2)

    @classmethod
    def init_context(cls, config, engine_config):
        # The CPU fixture has no attention layers or flash-attention dependency.
        return nullcontext()
