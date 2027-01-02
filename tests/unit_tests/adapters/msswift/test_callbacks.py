"""Exercise Swift plugin checkpoints, step events and native HF token counts."""

import os
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from transformers import Trainer, TrainerControl, TrainerState
from transformers.trainer_callback import CallbackHandler, DefaultFlowCallback

from torchturbo.adapters.msswift import engine_registry
from torchturbo.adapters.msswift.trainer import TurboTrainerMixin
from torchturbo.engine import args as engine_args
from torchturbo.engine.config import MoEConfig
from torchturbo.engine.plugins import DatasetPlugin


class _BaseTrainer(Trainer):
    """Use the real HF callback handler and batch collection without loading a model."""

    def __init__(self, args, train_dataset, template, accelerator):
        self.args = args
        self.accelerator = accelerator
        self.model = torch.nn.Linear(1, 1)
        self.train_dataset = train_dataset
        self.callback_handler = CallbackHandler([DefaultFlowCallback], None, None, None, None)
        self.model_accepts_loss_kwargs = True
        self.compute_loss_func = None

    def train(self):
        handler = self.callback_handler
        state, control = TrainerState(), TrainerControl()
        handler.on_train_begin(self.args, state, control)
        handler.on_substep_end(self.args, state, control)
        state.global_step = 1
        handler.on_step_end(self.args, state, control)


class _Trainer(TurboTrainerMixin, _BaseTrainer):
    pass


@pytest.fixture
def setup_trainer(monkeypatch, tmp_path):
    engine = Mock(model_name_or_path=str(tmp_path / "source"))
    engine.config.moe = MoEConfig()
    engine.config.backend_config.cpu_offload.enabled = False
    engine.resolve_gradient_accumulation_steps.return_value = 2
    monkeypatch.setattr(engine_registry, "get_engine_or_none", lambda: engine)
    monkeypatch.setattr(engine_registry, "get_engine", lambda: engine)
    plugin = Mock(spec=DatasetPlugin)
    plugin.get_dataloader.return_value.labels_shifted = True
    args = SimpleNamespace(
        world_size=4, n_gpu=0, average_tokens_across_devices=True, save_only_model=False,
        max_steps=2, gradient_accumulation_steps=1, output_dir=str(tmp_path / "run"),
        logging_first_step=False, logging_strategy="no", eval_strategy="no", save_strategy="no",
    )
    accelerator = Mock(parallelism_config=None)
    options = dict(args=args, train_dataset=[{}], template=SimpleNamespace(packing=False),
                   accelerator=accelerator, dataset_plugin=plugin)
    return options, engine, plugin


def test_dataset_checkpoint_state_is_engine_owned(setup_trainer):
    options, engine, plugin = setup_trainer
    trainer = _Trainer(**options)
    engine.register_dataset_state.assert_called_once_with(plugin, trainer.train_dataset)

    trainer._load_from_checkpoint("/saved/first")
    engine.load_from_checkpoint.assert_called_once_with(trainer.model, "/saved/first")
    plugin.load_state.assert_not_called()

    trainer.state = TrainerState(global_step=2)
    trainer.lr_scheduler = None
    trainer._save_optimizer_and_scheduler("/saved/checkpoint-2")
    engine.save_optimizer_and_scheduler.assert_called_once_with(
        trainer.model, engine.optimizer, trainer.lr_scheduler,
        "/saved/checkpoint-2", global_step=2,
    )
    plugin.save_state.assert_not_called()


def test_training_advances_metrics_and_profiler_once_per_step(setup_trainer, monkeypatch):
    options, engine, plugin = setup_trainer
    profiling_callbacks = []
    for profiling, snapshots in [(True, None), (False, 2), (False, None)]:
        config = SimpleNamespace(profiling=profiling, memory_snapshot_steps=snapshots)
        monkeypatch.setattr(engine_args, "get_torchturbo_args", lambda: config)
        trainer = _Trainer(**options)
        trainer.train()
        callbacks = trainer.callback_handler.callbacks
        assert sum(type(cb).__name__ == "EngineMetricsCallback" for cb in callbacks) == 1
        profiling_callbacks.append(
            sum(type(cb).__name__ == "TorchTurboProfilingCallback" for cb in callbacks)
        )
    assert profiling_callbacks == [1, 1, 0]
    assert engine.reset_metrics.call_count == engine.finish_step.call_count == 3
    assert engine.start_profiling.call_args_list == [
        call(options["args"].output_dir, True, None), call(options["args"].output_dir, False, 2),
    ]
    assert engine.step_profiling.call_count == engine.stop_profiling.call_count == 2
    assert plugin.close.call_count == 3


def test_expert_bias_updates_after_last_backward_before_clipping(setup_trainer):
    options, engine, _ = setup_trainer
    trainer = _Trainer(**options)
    accelerator = trainer.accelerator
    weight = torch.tensor(1.0, requires_grad=True)
    events = []
    engine.before_optimizer_step.side_effect = lambda: events.append(("finalize", weight.grad.item()))
    engine.clip_grad_norm_.side_effect = lambda *_: events.append(("clip", weight.grad.item()))

    # One full accumulation window followed by a single remaining microbatch.
    for sync in (False, True, True):
        accelerator.sync_gradients = sync
        accelerator.backward(2 * weight)
        if sync:
            accelerator.clip_grad_norm_([weight], 1.0)
            weight.grad = None

    assert events == [("finalize", 4.0), ("clip", 4.0), ("finalize", 2.0), ("clip", 2.0)]
    engine.finish_step.assert_not_called()


def test_profiling_failure_still_closes_plugin(setup_trainer, monkeypatch):
    options, engine, plugin = setup_trainer
    monkeypatch.setattr(engine_args, "get_torchturbo_args", lambda: engine_args.TorchTurboArgs(profiling=True))
    engine.stop_profiling.side_effect = RuntimeError("profiler failed")
    trainer = _Trainer(**options)
    with pytest.raises(RuntimeError, match="profiler failed"):
        trainer.train()
    plugin.close.assert_called_once_with(trainer.train_dataset)


def test_stream_uses_hf_count_across_microbatches_and_ranks(setup_trainer):
    options, _, _ = setup_trainer
    trainer = _Trainer(**options)
    device = torch.device("cpu")
    rows = [{"labels": torch.tensor([[-100, 6]])},
            {"labels": torch.tensor([[4, 6]])}]
    gather = trainer.accelerator.gather
    gather.return_value = torch.tensor([3, 3, 5, 5])
    batches, count = trainer.get_batch_samples(iter(rows), 2, device)
    assert batches == rows and count.item() == 16
    gather.assert_called_once_with(torch.tensor(3))
    empty = [{"labels": torch.full((1, 2), -100)}]
    gather.return_value = torch.tensor([0, 0, 5, 5])
    assert trainer.get_batch_samples(iter(empty), 2, device)[1].item() == 10
    gather.return_value = torch.zeros(4, dtype=torch.long)
    assert trainer.get_batch_samples(iter(empty), 2, device)[1].item() == 0
    assert trainer.get_batch_samples(iter([]), 2, device) == ([], None)
    # HF evaluation still owns the per-batch count.
    assert trainer._get_num_items_in_batch(empty, device).item() == 0


def test_stream_rejects_incompatible_token_reductions(setup_trainer):
    options, _, _ = setup_trainer
    options["args"].average_tokens_across_devices = False
    with pytest.raises(ValueError, match="average_tokens_across_devices"):
        _Trainer(**options)
    options["args"].average_tokens_across_devices = True
    options["accelerator"].parallelism_config = SimpleNamespace(non_data_parallel_size=2)
    with pytest.raises(ValueError, match="Accelerate"):
        _Trainer(**options)


def test_supervised_tokens_require_world_count_without_dataset_plugin(setup_trainer):
    options, engine, _ = setup_trainer
    options["dataset_plugin"] = None
    options["args"].average_tokens_across_devices = False
    engine.config.moe = MoEConfig(z_loss_coeff=0.1, z_loss_normalization="supervised_tokens")
    with pytest.raises(ValueError, match="average_tokens_across_devices"):
        _Trainer(**options)


def test_ordinary_batches_keep_native_policy(setup_trainer):
    options, _, plugin = setup_trainer
    options["args"].average_tokens_across_devices = False
    plugin.get_dataloader.return_value = None
    trainer = _Trainer(**options)
    rows = [{"labels": torch.full((1, 3), -100)}]
    _, count = trainer.get_batch_samples(iter(rows), 1, torch.device("cpu"))
    assert count.item() == 0
    trainer.accelerator.gather.assert_not_called()
