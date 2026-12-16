"""Forward Swift trainer events to the data plugin and TorchTurbo engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

if TYPE_CHECKING:
    from ...engine import TorchTurboEngine
    from ...engine.plugins import DatasetPlugin


class DatasetCheckpointCallback(TrainerCallback):
    """Save each rank's data cursor after Swift writes a resumable checkpoint."""

    def __init__(self, plugin: DatasetPlugin, dataset: Any) -> None:
        self.plugin = plugin
        self.dataset = dataset

    def on_save(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if not args.save_only_model:
            self.plugin.save_state(self.dataset, state.last_model_checkpoint, state.global_step)


class TorchTurboStepCallback(TrainerCallback):
    """Advance metrics and optional profiling once per accumulation cycle."""

    def __init__(self, engine: TorchTurboEngine) -> None:
        self.engine = engine
        self.profiling_enabled = False

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self.engine.reset_metrics()

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self.engine.finish_step()
        if self.profiling_enabled:
            self.engine.step_profiling()
