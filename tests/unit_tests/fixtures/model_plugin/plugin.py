"""An external model with distinct public and checkpoint names."""

from torchturbo.models import ModelPlugin, TurboModelSpec
from torchturbo.plugins import register_plugin

from example_vlm.model import ExampleModel


@register_plugin("example")
class ExamplePlugin(ModelPlugin):
    def get_model_specs(self) -> list[TurboModelSpec]:
        return [
            TurboModelSpec(
                name="example",
                model_cls=ExampleModel,
                template_package="example_vlm",
            )
        ]
