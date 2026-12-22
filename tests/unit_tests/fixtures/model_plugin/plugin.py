"""An external model with distinct public and checkpoint names."""

from torchturbo.engine import ModelPlugin, register_plugin
from torchturbo.models import ImportRef, TurboModelSpec


@register_plugin("example")
class ExamplePlugin(ModelPlugin):
    def get_model_specs(self) -> list[TurboModelSpec]:
        return [
            TurboModelSpec(
                name="example",
                model_type="example_vlm",
                model_cls=ImportRef("example_vlm.model", "ExampleModel"),
                config_cls=ImportRef("example_vlm.model", "ExampleConfig"),
                template_package="example_vlm",
            )
        ]
