"""Exercise DeepSeek V4.1 Frozen Host Engram through Engine HF and DCP."""

import argparse
from datetime import timedelta
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from transformers import PreTrainedTokenizerFast

from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.checkpoint.format import CheckpointFormat
from torchturbo.engine.checkpoint.layout import HF_INDEX_FILE, HF_MODEL_DIR
from torchturbo.engine.checkpoint.metadata import SCHEMA_VERSION, load_metadata, save_metadata
from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig, OpsConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM
from torchturbo.models.deepseek_v41.engram import NgramHashState, build_compressed_token_map, token_map_digest
from torchturbo.models.modules.cpu_resident import NodeSharedCPUResidentParameter
from torchturbo.parallel import FSDPParallelPlan
from torchturbo.runtime.cpu import CpuRuntime
from torchturbo.runtime.npu import NpuRuntime

if __package__:
    from .helpers import hf_tensors, make_fixture
else:
    from helpers import hf_tensors, make_fixture


TABLE = "layers.1.engram.embed.weight"
PROJECTIONS = ("wkv.weight", "q_weight", "k_weight")


def _tensor(path: Path, key: str) -> torch.Tensor:
    index = json.loads((path / HF_INDEX_FILE).read_text())
    return load_file(path / index["weight_map"][key])[key]


def test_engram_rejects_invalid_lookup_config(config):
    text = config.text_config
    text.engram_compressed_vocab_size += 1
    with pytest.raises(RuntimeError, match="compressed vocab size mismatch"):
        NgramHashState(config, text).build(torch.device("cpu"))
    text.engram_compressed_vocab_size -= 1
    text.engram_num_embeddings = [1]
    with pytest.raises(ValueError, match="do not cover"):
        NgramHashState(config, text).build(torch.device("cpu"))
    text.engram_layer_ids = [1, 1]
    text.engram_num_embeddings = [64, 64]
    with pytest.raises(ValueError, match="layer ids must be unique"):
        NgramHashState(config, text).build(torch.device("cpu"))


@pytest.mark.parametrize("framework", ["lf", "swift"])
def test_host_resume_checks_ordered_token_map(tmp_path, framework):
    def tokenizer(words):
        vocab = {word: i for i, word in enumerate(words)}
        return PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")))

    source = tokenizer(["<unk>", "word", "WORD", "text"])
    changed = tokenizer(["<unk>", "word", "text", "WORD"])
    mapping, size = build_compressed_token_map(source)
    other, other_size = build_compressed_token_map(changed)
    assert size == other_size and mapping != other

    text = {
        "train_engram": False, "indexer_kl_loss_coeff": 0,
        "engram_layer_ids": [1], "engram_num_embeddings": [67], "engram_token_map_digest": token_map_digest(mapping),
    }
    legacy = {**text, "engram_host_offload": True}
    output = tmp_path / "run output"
    checkpoint = output / "checkpoint-2"
    save_metadata({"schema_version": SCHEMA_VERSION, "model_config": {"text_config": legacy}}, str(checkpoint))
    launcher = Path(__file__).parents[4] / "scripts/runs/deepseek_v41" / f"{framework}_text_sft.sh"
    model = tmp_path / "model"
    env = dict(os.environ, MODEL=str(model), RESUME_FROM_CHECKPOINT=str(checkpoint),
               DATASET="tiny", DATASET_DIR=str(tmp_path), OUTPUT_DIR=str(output), NNODES="1")
    cmd = ["bash", launcher, "--print-command"]
    source.save_pretrained(model)
    DeepseekV41Config(text_config=text).save_pretrained(model)
    assert "--resume_from_checkpoint" in subprocess.check_output(cmd, env=env, text=True, timeout=60)
    DeepseekV41Config(text_config={**text, "indexer_kl_loss_coeff": 0.5}).save_pretrained(model)
    result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=60, check=False)
    assert result.returncode != 0 and "indexer_kl_loss_coeff conflicts" in result.stderr
    DeepseekV41Config(text_config={**text, "engram_pad_token_id": 1}).save_pretrained(model)
    result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=60, check=False)
    assert result.returncode != 0 and "Engram layout conflicts" in result.stderr
    DeepseekV41Config(text_config=text).save_pretrained(model)
    changed.save_pretrained(model)
    result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=60, check=False)
    assert result.returncode != 0 and "Engram token map mismatch" in result.stderr
    source.save_pretrained(model)
    del text["engram_token_map_digest"]
    save_metadata({"schema_version": SCHEMA_VERSION, "model_config": {"text_config": text}}, str(checkpoint))
    result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=60, check=True)
    assert "Cannot verify the Engram token map" in result.stdout + result.stderr


def test_lf_rejects_implicit_resume(tmp_path):
    output = tmp_path / "run output"
    launcher = Path(__file__).parents[4] / "scripts/runs/deepseek_v41/lf_text_sft.sh"
    env = dict(os.environ, MODEL="model", DATASET="tiny", DATASET_DIR=str(tmp_path),
               OUTPUT_DIR=str(output), RESUME_FROM_CHECKPOINT="", NNODES="1")
    cmd = ["bash", launcher, "--print-command"]
    subprocess.check_output(cmd, env=env, text=True, timeout=60)
    (output / "checkpoint-1.tmp").mkdir(parents=True)
    (output / "checkpoint-99").touch()
    subprocess.check_output(cmd, env=env, text=True, timeout=60)
    (output / "checkpoint-2").mkdir()
    (output / "checkpoint-10").mkdir()
    result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=60, check=False)
    assert result.returncode != 0 and "RESUME_FROM_CHECKPOINT" in result.stderr
    assert str(output / "checkpoint-10") in result.stderr


def test_npu_host_engram_rejects_full_fsdp_offload(config):
    from torchturbo.models.deepseek_v41.model import _validate_sft_config

    engine_config = EngineConfig()
    engine_config.backend_config.cpu_offload.enabled = True
    with patch("torchturbo.models.deepseek_v41.model.get_device_runtime", NpuRuntime):
        with pytest.raises(ValueError, match="full FSDP CPU offload"):
            _validate_sft_config(config.text_config, engine_config)
        config.text_config.engram_layer_ids = config.text_config.engram_num_embeddings = []
        _validate_sft_config(config.text_config, engine_config)


def test_trainable_table_setting_is_rejected(config):
    with pytest.raises(ValueError, match="frozen"):
        DeepseekV41Config(text_config={"train_engram": True})
    config.text_config.train_engram = True
    with pytest.raises(ValueError, match="frozen"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
            pytest.fail("Trainable table requests must not silently freeze the table")


@pytest.mark.parametrize("runtime", [CpuRuntime, NpuRuntime])
def test_engram_hf_round_trip_and_source_checks(tmp_path, monkeypatch, runtime, node_group):
    monkeypatch.setattr(
        "torchturbo.models.deepseek_v41.model.NodeSharedCPUResidentParameter",
        partial(NodeSharedCPUResidentParameter, directory=tmp_path),
    )
    source = tmp_path / "source"
    make_fixture(source)
    monkeypatch.setattr("torchturbo.models.deepseek_v41.model.get_device_runtime", runtime)
    host_engram = runtime is NpuRuntime
    original = (source / "config.json").read_bytes()
    engine = TorchTurboEngine(EngineConfig())
    model = engine.prepare_model(str(source))
    table = model.layers[1].engram.embed
    assert isinstance(table, torch.nn.Embedding) and not model.config.text_config.train_engram
    assert isinstance(table.weight, NodeSharedCPUResidentParameter) == host_engram
    checkpoint = str(tmp_path / "native")
    engine.save_model(model, checkpoint, format=CheckpointFormat.NATIVE)
    metadata = load_metadata(checkpoint)
    saved = metadata["model_config"]
    assert "engram_host_offload" not in saved["text_config"]
    digest = saved["text_config"]["engram_token_map_digest"]
    assert digest.startswith("v1:") and len(digest) == 67
    assert DeepseekV41Config.from_dict(saved).text_config.engram_token_map_digest == digest
    assert (source / "config.json").read_bytes() == original

    table.weight.fill_(-1)
    engine.load_from_checkpoint(model, checkpoint)
    torch.testing.assert_close(_local(table.weight), _tensor(source, TABLE), atol=0, rtol=0, check_dtype=host_engram)
    if not host_engram:
        return

    engine.save_model(model, str(tmp_path / "export"), format=CheckpointFormat.HF)
    exported = tmp_path / "export" / HF_MODEL_DIR
    restored = TorchTurboEngine(EngineConfig()).prepare_model(str(exported))
    actual = restored.layers[1].engram.embed
    assert isinstance(actual, torch.nn.Embedding)
    assert isinstance(actual.weight, NodeSharedCPUResidentParameter)
    torch.testing.assert_close(actual.weight, _tensor(source, TABLE), atol=0, rtol=0)

    path = exported / json.loads((exported / HF_INDEX_FILE).read_text())["weight_map"][TABLE]
    values = {key: value.clone() for key, value in load_file(path).items()}
    save_file({**values, TABLE: values[TABLE][:-1]}, path)
    with pytest.raises(ValueError, match="cover the leading dimension"):
        TorchTurboEngine(EngineConfig()).prepare_model(str(exported))
    values[TABLE] = values[TABLE].float()
    save_file(values, path)
    with pytest.raises(ValueError, match="BF16 checkpoint"):
        TorchTurboEngine(EngineConfig()).prepare_model(str(exported))


def _local(value: torch.Tensor) -> torch.Tensor:
    return (value.to_local() if isinstance(value, DTensor) else value).detach().cpu().clone()


def exercise_engine(
    root: Path, mode: str, device: torch.device, *, deterministic: bool = True, checkpointing: bool = True,
) -> None:
    rank = dist.get_rank()
    device = torch.device(device)
    source = root / "source"
    if rank == 0 and mode == "native" and not source.exists():
        make_fixture(source, wide=device.type == "npu")
    dist.barrier()
    # On CPU only the uninterrupted reference uses an ordinary embedding.
    host_engram = device.type == "npu" or mode != "native"
    engine = TorchTurboEngine(EngineConfig(
        # Pin only the compressor for the reduced hidden size.
        ops=OpsConfig(overrides={"csa2_compressor": "torch_csa2_compressor"}),
        parallel_plan=FSDPParallelPlan(ep_size=2, sp_size=1),
        activation_checkpointing=ActivationCheckpointingConfig(enabled=checkpointing),
        use_deterministic_algorithms=deterministic,
    ))
    model = engine.prepare_model(str(source))
    model.train()
    engram = model.layers[1].engram
    table = engram.embed
    original = _tensor(source, TABLE)
    assert isinstance(table, torch.nn.Embedding)
    assert not table.weight.requires_grad
    if host_engram:
        assert model.engram_hash.token_map.device.type == "cpu"
        assert table.weight.device.type == "cpu" and table.weight.dtype == torch.bfloat16
        assert isinstance(table.weight, NodeSharedCPUResidentParameter)
        assert table.weight.is_shared() and table.weight.shard_sizes == (67,)
        torch.testing.assert_close(table.weight, original, atol=0, rtol=0)
    optimizer = engine.prepare_optimizer(torch.optim.AdamW, lr=0.001, weight_decay=0.0)
    scheduler = engine.prepare_lr_scheduler(torch.optim.lr_scheduler.StepLR, step_size=1, gamma=0.9)
    checkpoint = str(root / "checkpoint")
    if mode == "resume":
        if dist.get_rank(table.weight.group) == 0:
            table.weight.fill_(-1)
        dist.barrier()
        engine.load_from_checkpoint(model, checkpoint)
        engine.load_optimizer_and_scheduler(model, optimizer, scheduler, checkpoint)
        torch.testing.assert_close(table.weight, original, atol=0, rtol=0)
        assert scheduler.last_epoch == 2
    lookups = []
    table.register_forward_pre_hook(lambda _, args: lookups.append(args[0].shape[:2]))
    step_evidence = {}
    for step in (range(2, 3) if mode == "resume" else range(3)):
        optimizer.zero_grad(set_to_none=True)
        ids = torch.tensor([[4, 5, 8, 10, 12, 15, 17, 20]], device=device) + step + rank % 2
        cu = torch.tensor([0, 5, 8], dtype=torch.int32, device=device)
        loss, output = engine.compute_loss(model, {
            "input_ids": ids, "labels": ids.clone(), "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
            "max_length_q": 5, "max_length_k": 5,
        }, return_outputs=True)
        loss.backward()
        if host_engram:
            assert lookups == [ids.shape]
        lookups.clear()
        engine.clip_grad_norm_(model.parameters(), max_norm=1e6)
        projections = [engram.get_parameter(name) for name in PROJECTIONS]
        assert all(p.requires_grad and p.grad is not None and torch.isfinite(_local(p.grad)).all() for p in projections)
        assert torch.count_nonzero(_local(projections[0].grad)) > 0
        assert table.weight.grad is None
        gradients = {name: _local(p.grad) for name, p in model.named_parameters() if p.grad is not None}
        step_evidence[step] = (loss.detach().cpu(), output.logits.detach().cpu(), gradients)
        optimizer.step()
        scheduler.step()
        if mode == "continuous" and step == 1:
            engine.save_model(model, checkpoint, format=CheckpointFormat.NATIVE)
            engine.save_optimizer_and_scheduler(model, optimizer, scheduler, checkpoint)
    assert scheduler.last_epoch == 3
    destination = root / f"{mode}-hf"
    engine.save_model(model, str(destination), format=CheckpointFormat.HF)
    torch.testing.assert_close(_tensor(destination / HF_MODEL_DIR, TABLE), original, atol=0, rtol=0)
    if mode == "resume":
        if dist.get_rank(table.weight.group) == 0:
            table.weight.zero_()
        dist.barrier()
        engine.load_from_checkpoint(model, str(destination))
        torch.testing.assert_close(table.weight, original, atol=0, rtol=0)
    torch.save(step_evidence, root / f"{mode}-rank{rank}.pt")


def compare_runs(root: Path, world_size: int) -> None:
    for rank in range(world_size):
        native = torch.load(root / f"native-rank{rank}.pt", weights_only=True)
        continuous = torch.load(root / f"continuous-rank{rank}.pt", weights_only=True)
        resumed = torch.load(root / f"resume-rank{rank}.pt", weights_only=True)
        torch.testing.assert_close(continuous, native, rtol=0, atol=0)
        torch.testing.assert_close(resumed, {2: continuous[2]}, rtol=0, atol=0)
    exports = [hf_tensors(root / f"{mode}-hf" / HF_MODEL_DIR) for mode in ("native", "continuous", "resume")]
    for candidate in exports[1:]:
        torch.testing.assert_close(candidate, exports[0], rtol=0, atol=0)
    (root / "result.json").write_text(json.dumps({"ranks": world_size, "exact_hf_tensors": len(exports[0])}) + "\n")


def _cpu_worker(rank: int, root: Path, mode: str, size: int) -> None:
    dist.init_process_group(
        "gloo", init_method=(root / f"{mode}-gloo").as_uri(), rank=rank, world_size=size,
        timeout=timedelta(seconds=90),
    )
    try:
        runtime = CpuRuntime if mode == "native" else NpuRuntime
        with (
            patch("torchturbo.models.deepseek_v41.model.get_device_runtime", runtime),
            patch(
                "torchturbo.models.deepseek_v41.model.NodeSharedCPUResidentParameter",
                partial(NodeSharedCPUResidentParameter, directory=root),
            ),
        ):
            exercise_engine(root, mode, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


def test_engine_ep2_frozen_host_engram_resume_and_hf(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    for mode in ("native", "continuous", "resume"):
        torch.multiprocessing.spawn(_cpu_worker, (tmp_path, mode, 2), nprocs=2)
    compare_runs(tmp_path, 2)


def main() -> None:
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("native", "continuous", "resume", "compare"), required=True)
    args = parser.parse_args()
    if args.mode == "compare":
        compare_runs(args.root, 4)
        return
    import acl  # noqa: F401 -- Verify the selected process environment.
    import torch_npu  # noqa: F401 -- Register the NPU backend.

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    try:
        exercise_engine(args.root, args.mode, torch.device("npu", local_rank))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
