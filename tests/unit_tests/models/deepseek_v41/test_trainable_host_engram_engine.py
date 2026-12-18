"""Exercise Host Engram parameter ownership through TorchTurboEngine."""

from datetime import timedelta
import sys
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from transformers import AutoModelForCausalLM

from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.checkpoint.format import CheckpointFormat
from torchturbo.engine.config import EngineConfig, FreezePolicy
from torchturbo.models.deepseek_v41 import DeepseekV41Config
from torchturbo.models.deepseek_v41.engram.host_embedding import TrainableHostEmbedding

from .test_host_engram_engine import TABLE, _local, make_fixture


@pytest.fixture
def trainable_engram_source(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1,
                            timeout=timedelta(seconds=30))
    try:
        source = tmp_path / "source"
        make_fixture(source)
        yield source
    finally:
        dist.destroy_process_group()


def _prepare_trainable_engram(source):
    config = DeepseekV41Config.from_pretrained(source)
    config.text_config.engram_host_offload = config.text_config.train_engram = True
    engine = TorchTurboEngine(EngineConfig())
    model = engine.prepare_model(str(source), init_kwargs={"config": config})
    optimizer = engine.prepare_optimizer(torch.optim.AdamW, lr=0.01, weight_decay=0.0)
    scheduler = engine.prepare_lr_scheduler(torch.optim.lr_scheduler.StepLR, step_size=1, gamma=0.9)
    return engine, model, optimizer, scheduler


def _backward_engram(engine, model, optimizer, token_offset=0):
    tokens = torch.tensor([[4, 5, 8, 10, 12]]) + token_offset
    cu = torch.tensor([0, 5], dtype=torch.int32)
    batch = dict(input_ids=tokens, labels=tokens.clone(), cu_seq_lens_q=cu, cu_seq_lens_k=cu,
                 max_length_q=5, max_length_k=5)
    optimizer.zero_grad()
    loss = engine.compute_loss(model, batch)
    loss.backward()
    return loss.detach()


def _checkpoint_files(path):
    return {item.relative_to(path): item.read_bytes() for item in path.rglob("*") if item.is_file()}


@pytest.mark.parametrize("synchronized", [False, True], ids=["pending", "synchronized"])
def test_optimizer_save_rejects_unconsumed_engram_gradients_before_reset(
    tmp_path, monkeypatch, trainable_engram_source, synchronized,
):
    engine, model, optimizer, scheduler = _prepare_trainable_engram(trainable_engram_source)
    path = tmp_path / "checkpoint"
    _backward_engram(engine, model, optimizer)
    optimizer.step()
    scheduler.step()
    engine.save_model(model, str(path), format=CheckpointFormat.NATIVE)
    engine.save_optimizer_and_scheduler(model, optimizer, scheduler, str(path))
    before = _checkpoint_files(path)

    _backward_engram(engine, model, optimizer, token_offset=1)
    controller = model.get_external_gradient_controller()
    assert controller.tables[TABLE].pending_gradients and controller.gradients is None
    if synchronized:
        controller.synchronize()
        assert not controller.tables[TABLE].pending_gradients
        assert controller.gradients[TABLE][0].numel() > 0

    reset = Mock(wraps=engine.checkpoint._reset_optimizer_checkpoint)
    monkeypatch.setattr(engine.checkpoint, "_reset_optimizer_checkpoint", reset)
    with pytest.raises(RuntimeError, match="clear Host Engram gradients first"):
        engine.save_optimizer_and_scheduler(model, optimizer, scheduler, str(path))
    reset.assert_not_called()
    assert _checkpoint_files(path) == before

    for model_format in (CheckpointFormat.NATIVE, CheckpointFormat.HF):
        engine.save_model(model, str(tmp_path / model_format.value), format=model_format)

    optimizer.zero_grad()
    engine.save_optimizer_and_scheduler(model, optimizer, scheduler, str(path))
    reset.assert_called_once_with(str(path))


@pytest.mark.parametrize("save_part", ["native", "hf", "optimizer"])
def test_failed_joint_step_preserves_existing_engine_checkpoint(
    tmp_path, monkeypatch, trainable_engram_source, save_part,
):
    engine, model, optimizer, scheduler = _prepare_trainable_engram(trainable_engram_source)
    path = tmp_path / "checkpoint"
    _backward_engram(engine, model, optimizer)
    optimizer.step()
    scheduler.step()
    engine.save_model(model, str(path), format=CheckpointFormat.NATIVE)
    engine.save_optimizer_and_scheduler(model, optimizer, scheduler, str(path))

    before = _checkpoint_files(path)
    _backward_engram(engine, model, optimizer)
    write_dense = optimizer.dense_optimizer.step

    def fail_after_update():
        write_dense()
        raise RuntimeError("injected dense write failure")

    monkeypatch.setattr(optimizer.dense_optimizer, "step", fail_after_update)
    with pytest.raises(RuntimeError, match="Restart from a complete checkpoint"):
        optimizer.step()

    reset_model = Mock(wraps=engine.checkpoint._reset_checkpoint)
    reset_optimizer = Mock(wraps=engine.checkpoint._reset_optimizer_checkpoint)
    monkeypatch.setattr(engine.checkpoint, "_reset_checkpoint", reset_model)
    monkeypatch.setattr(engine.checkpoint, "_reset_optimizer_checkpoint", reset_optimizer)
    with pytest.raises(RuntimeError, match="Restart from a complete checkpoint"):
        if save_part == "optimizer":
            engine.save_optimizer_and_scheduler(model, optimizer, scheduler, str(path))
        else:
            engine.save_model(model, str(path), format=CheckpointFormat(save_part))
    reset_model.assert_not_called()
    reset_optimizer.assert_not_called()
    assert _checkpoint_files(path) == before, "The existing complete checkpoint changed after a failed step."


@pytest.mark.parametrize("failure_stage", ["dense", "sparse"])
def test_failed_joint_step_requires_fresh_engine_resume(
    tmp_path, monkeypatch, trainable_engram_source, failure_stage,
):
    source = trainable_engram_source
    engine, model, optimizer, scheduler = _prepare_trainable_engram(source)
    checkpoint = str(tmp_path / "checkpoint")
    _backward_engram(engine, model, optimizer)
    optimizer.step()
    scheduler.step()
    engine.save_model(model, checkpoint, format=CheckpointFormat.NATIVE)
    engine.save_optimizer_and_scheduler(model, optimizer, scheduler, checkpoint)

    controller = model.get_external_gradient_controller()
    before_failure = _local(model.head.weight)
    _backward_engram(engine, model, optimizer, token_offset=1)
    if failure_stage == "dense":
        target, method, write = optimizer.dense_optimizer, "step", optimizer.dense_optimizer.step
    else:
        target, method, write = controller, "apply_step", controller.apply_step

    def fail_after_write(*args, **kwargs):
        write(*args, **kwargs)
        raise RuntimeError("injected optimizer write failure")

    with monkeypatch.context() as fault:
        fault.setattr(target, method, fail_after_write)
        with pytest.raises(RuntimeError, match="Restart from a complete checkpoint") as failure:
            optimizer.step()
    assert "injected optimizer write failure" in str(failure.value.__cause__)
    assert not torch.equal(_local(model.head.weight), before_failure)
    assert controller.states[TABLE].step_count == (1 if failure_stage == "dense" else 2)
    assert scheduler.last_epoch == 1
    optimizer.zero_grad()
    assert controller.update_failed
    with monkeypatch.context() as retry:
        dense_write = Mock(wraps=optimizer.dense_optimizer.step)
        sparse_write = Mock(wraps=controller.apply_step)
        retry.setattr(optimizer.dense_optimizer, "step", dense_write)
        retry.setattr(controller, "apply_step", sparse_write)
        with pytest.raises(RuntimeError, match="Restart from a complete checkpoint"):
            optimizer.step()
        dense_write.assert_not_called()
        sparse_write.assert_not_called()
    with pytest.raises(RuntimeError, match="Restart from a complete checkpoint"):
        engine.save_model(model, checkpoint, format=CheckpointFormat.NATIVE)

    reference_engine, reference, reference_optimizer, reference_scheduler = _prepare_trainable_engram(source)
    _backward_engram(reference_engine, reference, reference_optimizer)
    reference_optimizer.step()
    reference_scheduler.step()
    expected_loss = _backward_engram(reference_engine, reference, reference_optimizer, token_offset=1)
    reference_optimizer.step()
    reference_scheduler.step()

    fresh, restored, restored_optimizer, restored_scheduler = _prepare_trainable_engram(source)
    fresh.load_from_checkpoint(restored, checkpoint)
    fresh.load_optimizer_and_scheduler(restored, restored_optimizer, restored_scheduler, checkpoint)
    restored_controller = restored.get_external_gradient_controller()
    assert not restored_controller.update_failed
    assert restored_controller.states[TABLE].step_count == 1
    assert restored_optimizer.dense_optimizer.state[restored.head.weight]["step"].item() == 1
    assert restored_scheduler.last_epoch == 1
    actual_loss = _backward_engram(fresh, restored, restored_optimizer, token_offset=1)
    restored_optimizer.step()
    restored_scheduler.step()

    def parameters_and_moments(model, optimizer):
        state = optimizer.dense_optimizer.state
        weights = {name: _local(weight) for name, weight in model.named_parameters()}
        moments = {
            name: {key: _local(value) for key, value in state[weight].items()}
            for name, weight in model.named_parameters() if weight in state
        }
        controller = model.get_external_gradient_controller()
        sparse = {
            name: row_state.state_dict(controller.tables[name].weight.size(1))
            for name, row_state in controller.states.items()
        }
        return weights, moments, sparse

    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(
        parameters_and_moments(restored, restored_optimizer),
        parameters_and_moments(reference, reference_optimizer),
        rtol=0, atol=0,
    )
    assert restored_scheduler.state_dict() == reference_scheduler.state_dict()


@pytest.mark.parametrize("freeze_table", (False, True))
def test_engine_preserves_host_engram_ownership(tmp_path, monkeypatch, freeze_table):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        source = tmp_path / "source"
        make_fixture(source)
        config = DeepseekV41Config.from_pretrained(
            source,
            text_config={
                **DeepseekV41Config.from_pretrained(source).text_config.to_dict(),
                "engram_host_offload": True, "train_engram": True,
            },
        )
        with pytest.raises(NotImplementedError, match="requires the TorchTurbo Engine"):
            AutoModelForCausalLM.from_config(config)
        patterns = (TABLE, "layers.1.engram.wkv.weight") if freeze_table else ()
        engine = TorchTurboEngine(EngineConfig(freeze_policy=FreezePolicy(patterns=patterns)))
        model = engine.prepare_model(str(source), init_kwargs={"config": config})
        table = model.layers[1].engram.embed
        assert isinstance(table, TrainableHostEmbedding) and table.hf_rows_loaded
        assert table.weight.device.type == "cpu" and table.weight.dtype == torch.bfloat16
        expected = () if freeze_table else (table.weight,)
        assert model.get_externally_optimized_parameters() == expected
        dense = engine.prepare_optimizer(torch.optim.AdamW, lr=0.001, weight_decay=0.01)
        dense_ids = {id(parameter) for group in dense.param_groups for parameter in group["params"]}
        assert id(table.weight) not in dense_ids
        assert dense_ids == {
            id(parameter) for name, parameter in model.named_parameters()
            if parameter.requires_grad and name != TABLE
        }
        assert table.weight.requires_grad is not freeze_table
        assert model.layers[1].engram.wkv.weight.requires_grad is not freeze_table
        ids = torch.tensor([[4, 5, 8, 10, 12]])
        cu = torch.tensor([0, 5], dtype=torch.int32)
        batch = {
            "input_ids": ids, "labels": ids.clone(), "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
            "max_length_q": 5, "max_length_k": 5,
        }
        model.train()
        checkpoint = str(tmp_path / "checkpoint")
        if freeze_table:
            projection = model.layers[1].engram.wkv.weight
            before = (_local(table.weight), _local(projection))
            engine.compute_loss(model, batch).backward()
            assert table.weight.grad is None and projection.grad is None
            assert not table.pending_gradients
            dense.step()
            torch.testing.assert_close((_local(table.weight), _local(projection)), before, rtol=0, atol=0)
            engine.save_model(model, checkpoint, format=CheckpointFormat.NATIVE)
            engine.save_optimizer_and_scheduler(model, dense, None, checkpoint)
            engine.load_from_checkpoint(model, checkpoint)
            engine.load_optimizer_and_scheduler(model, dense, None, checkpoint)
            assert not table.weight.requires_grad and not projection.requires_grad
            assert model.get_externally_optimized_parameters() == ()
            torch.testing.assert_close((_local(table.weight), _local(projection)), before, rtol=0, atol=0)
        else:
            engine.compute_loss(model, batch).backward()
            dense.step()
            dense.zero_grad()
            engine.save_model(model, checkpoint, format=CheckpointFormat.NATIVE)
            engine.save_optimizer_and_scheduler(model, dense, None, checkpoint)
            engine.compute_loss(model, batch).backward()
            dense.step()
            dense.zero_grad()
            controller = model.get_external_gradient_controller()
            head_state = dense.dense_optimizer.state[model.head.weight]
            assert controller.states[TABLE].step_count == head_state["step"].item() == 2

            def fail_read(*args, **kwargs):
                raise OSError("simulated dense DCP read failure")

            with monkeypatch.context() as failed_load:
                failed_load.setattr(dcp, "load", fail_read)
                with pytest.raises(OSError, match="simulated dense DCP read failure"):
                    engine.load_optimizer_and_scheduler(model, dense, None, checkpoint)
            assert controller.states[TABLE].step_count == head_state["step"].item() == 2
            engine.load_from_checkpoint(model, checkpoint)
            engine.load_optimizer_and_scheduler(model, dense, None, checkpoint)
            restored = dense.dense_optimizer.state[model.head.weight]
            assert controller.states[TABLE].step_count == restored["step"].item() == 1
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("train", [False, True])
def test_sft_settings_reach_engine(trainable_engram_source, monkeypatch, train):
    from torchturbo.models.deepseek_v41.engram.host_embedding import FrozenHostEmbedding

    source = trainable_engram_source
    original = (source / "config.json").read_bytes()
    monkeypatch.setenv("DSV41_ENGRAM_HOST_OFFLOAD", "true")
    monkeypatch.setenv("DSV41_TRAIN_ENGRAM", str(train).lower())
    monkeypatch.setenv("DSV41_INDEXER_KL_LOSS_COEFF", "0")
    engine = TorchTurboEngine(EngineConfig())
    model = engine.prepare_model(str(source))
    table = model.layers[1].engram.embed
    assert type(table) is (TrainableHostEmbedding if train else FrozenHostEmbedding)
    assert model.config.text_config.train_engram is train
    assert (source / "config.json").read_bytes() == original
