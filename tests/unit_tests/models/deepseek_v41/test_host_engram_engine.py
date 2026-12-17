"""Exercise DeepSeek V4.1 Frozen Host Engram through Engine HF and DCP."""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import sys

import pytest
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.checkpoint.format import CheckpointFormat
from torchturbo.engine.checkpoint.layout import HF_INDEX_FILE, HF_MODEL_DIR
from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config
from torchturbo.models.deepseek_v41.engram.host_embedding import FrozenHostEmbedding
from torchturbo.models.deepseek_v41.engram.modeling import NgramHashState
from torchturbo.parallel import FSDPParallelPlan


TABLE = "layers.1.engram.embed.weight"
PROJECTIONS = ("wkv.weight", "q_weight", "k_weight")


def make_fixture(path: Path, *, wide: bool = False) -> None:
    text = {
        "vocab_size": 32, "hidden_size": 128 if wide else 16, "num_hidden_layers": 3,
        "num_attention_heads": 2, "head_dim": 512 if wide else 8, "qk_rope_head_dim": 64 if wide else 4,
        "q_lora_rank": 128 if wide else 8, "o_lora_rank": 32 if wide else 4, "o_groups": 1,
        "moe_intermediate_size": 64 if wide else 8, "n_routed_experts": 4, "num_experts_per_tok": 2,
        "hc_mult": 4 if wide else 2, "rms_norm_eps": 1e-6,
        "compress_ratios": [0, 2, 2], "kv_source_layer_ids": [1], "index_source_layer_ids": [1],
        "index_n_heads": 32 if wide else 2, "index_head_dim": 128 if wide else 4, "index_topk": 512 if wide else 8,
        "sliding_window": 128 if wide else 4, "max_position_embeddings": 128,
        "engram_layer_ids": [1], "engram_num_embeddings": [67],
        "engram_max_ngram_size": 2, "engram_n_heads": 1, "engram_head_dim": 4,
        "engram_vocab_size": 17, "engram_compressed_vocab_size": 32,
    }
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3}
    vocab.update({f"word{i}": i for i in range(4, 32)})
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>",
    )
    tokenizer.save_pretrained(path)
    config = DeepseekV41Config(text_config=text)
    config._name_or_path = str(path)
    torch.manual_seed(1806)
    model = AutoModelForCausalLM.from_config(config)
    table = model.layers[1].engram.embed
    table.weight = torch.nn.Parameter(
        (torch.arange(67 * 4).reshape(67, 4) / 4096).bfloat16(),
        requires_grad=False,
    )
    model.save_pretrained(path, max_shard_size="32KB" if wide else "4KB")


def _tensor(path: Path, key: str) -> torch.Tensor:
    index = json.loads((path / HF_INDEX_FILE).read_text())
    return load_file(path / index["weight_map"][key])[key]


def test_engram_fingerprint_tracks_effective_padding(tmp_path):
    make_fixture(tmp_path)
    config = DeepseekV41Config.from_pretrained(tmp_path)
    initial = NgramHashState(config, config.text_config)
    initial.build(torch.device("cpu"), str(tmp_path))
    config.text_config.engram_pad_token_id = 3
    changed = NgramHashState(config, config.text_config)
    changed.build(torch.device("cpu"), str(tmp_path))
    assert changed.hash_fingerprint != initial.hash_fingerprint


def _local(value: torch.Tensor) -> torch.Tensor:
    return (value.to_local() if isinstance(value, DTensor) else value).detach().cpu().clone()


def exercise_engine(root: Path, mode: str, device: torch.device) -> None:
    rank = dist.get_rank()
    device = torch.device(device)
    source = root / "source"
    if rank == 0 and mode == "native" and not source.exists():
        make_fixture(source, wide=device.type == "npu")
    dist.barrier()
    config = DeepseekV41Config.from_pretrained(source)
    config.text_config.engram_host_offload = mode != "native"
    engine = TorchTurboEngine(EngineConfig(
        parallel_plan=FSDPParallelPlan(ep_size=2, sp_size=1),
        activation_checkpointing=ActivationCheckpointingConfig(enabled=True),
        use_deterministic_algorithms=True,
    ))
    model = engine.prepare_model(str(source), init_kwargs={"config": config})
    model.train()
    engram = model.layers[1].engram
    table = engram.embed
    original = _tensor(source, TABLE)
    assert not table.weight.requires_grad
    if mode != "native":
        assert isinstance(table, FrozenHostEmbedding)
        assert table.weight.device.type == "cpu" and table.weight.dtype == torch.bfloat16
        assert (table.ep_size, table.weight.shape[0]) == (2, 34)
        padded = torch.nn.functional.pad(original, (0, 0, 0, 1))
        expected_rows = padded[table.ep_rank * 34:(table.ep_rank + 1) * 34]
        torch.testing.assert_close(table.weight, expected_rows, atol=0, rtol=0)
    optimizer = engine.prepare_optimizer(torch.optim.AdamW, lr=0.001, weight_decay=0.0)
    scheduler = engine.prepare_lr_scheduler(torch.optim.lr_scheduler.StepLR, step_size=1, gamma=0.9)
    checkpoint = str(root / "checkpoint")
    if mode == "resume":
        with torch.no_grad():
            table.weight.fill_(-1)
        engine.load_from_checkpoint(model, checkpoint)
        engine.load_optimizer_and_scheduler(model, optimizer, scheduler, checkpoint)
        torch.testing.assert_close(table.weight, expected_rows, atol=0, rtol=0)
        assert scheduler.last_epoch == 2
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
        engine.backend.clip_grad_norm_(model.parameters(), max_norm=1e6)
        projections = [engram.get_parameter(name) for name in PROJECTIONS]
        assert all(p.requires_grad and p.grad is not None and torch.isfinite(_local(p.grad)).all() for p in projections)
        assert torch.count_nonzero(_local(projections[0].grad)) > 0
        assert table.weight.grad is None
        step_evidence[step] = (loss.detach().cpu(), output.logits.detach().cpu(), [_local(p.grad) for p in projections])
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
        engine.load_from_checkpoint(model, str(destination))
        torch.testing.assert_close(table.weight, expected_rows, atol=0, rtol=0)
    torch.save(step_evidence, root / f"{mode}-rank{rank}.pt")


def compare_runs(root: Path, world_size: int) -> None:
    for rank in range(world_size):
        native = torch.load(root / f"native-rank{rank}.pt", weights_only=True)
        continuous = torch.load(root / f"continuous-rank{rank}.pt", weights_only=True)
        resumed = torch.load(root / f"resume-rank{rank}.pt", weights_only=True)
        torch.testing.assert_close(continuous, native, rtol=0, atol=0)
        torch.testing.assert_close(resumed, {2: continuous[2]}, rtol=0, atol=0)
    exports = []
    for mode in ("native", "continuous", "resume"):
        directory = root / f"{mode}-hf" / HF_MODEL_DIR
        index = json.loads((directory / HF_INDEX_FILE).read_text())["weight_map"]
        exports.append({key: value for name in set(index.values()) for key, value in load_file(directory / name).items()})
    for candidate in exports[1:]:
        torch.testing.assert_close(candidate, exports[0], rtol=0, atol=0)
    (root / "result.json").write_text(json.dumps({"ranks": world_size, "exact_hf_tensors": len(exports[0])}) + "\n")


def _cpu_worker(rank: int, root: Path, mode: str, size: int) -> None:
    dist.init_process_group(
        "gloo", init_method=(root / f"{mode}-gloo").as_uri(), rank=rank, world_size=size,
        timeout=timedelta(seconds=90),
    )
    try:
        exercise_engine(root, mode, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


def test_engine_ep2_frozen_host_engram_resume_and_hf(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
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
