"""An external model with distinct public and checkpoint names."""

from torchturbo.engine import ModelPlugin, register_plugin
from torchturbo.models import TurboModelSpec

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
