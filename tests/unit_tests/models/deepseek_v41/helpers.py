"""Shared reduced checkpoints and packed batches for DeepSeek V4.1 tests."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from torchturbo.engine.checkpoint.layout import HF_INDEX_FILE
from torchturbo.models.deepseek_v41 import DeepseekV41Config


def make_config(path: Path, *, vocab_size: int = 16, **overrides) -> DeepseekV41Config:
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3}
    vocab.update({f"word{i}": i for i in range(4, vocab_size)})
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>",
    )
    tokenizer.save_pretrained(path)
    config = DeepseekV41Config(text_config={
        "vocab_size": vocab_size, "hidden_size": 16, "num_hidden_layers": 3,
        "num_attention_heads": 2, "head_dim": 8, "qk_rope_head_dim": 4,
        "q_lora_rank": 8, "o_lora_rank": 4, "o_groups": 1,
        "moe_intermediate_size": 8, "n_routed_experts": 2, "num_experts_per_tok": 2,
        "hc_mult": 2, "sliding_window": 4, "max_position_embeddings": 64,
        "compress_ratios": [0, 2, 2], "kv_source_layer_ids": [1], "index_source_layer_ids": [1],
        "index_n_heads": 2, "index_head_dim": 4, "index_topk": 16,
        "engram_layer_ids": [1], "engram_num_embeddings": [64],
        "engram_max_ngram_size": 2, "engram_n_heads": 1, "engram_head_dim": 4,
        "engram_vocab_size": 17, "engram_compressed_vocab_size": vocab_size,
        **overrides,
    })
    config._name_or_path = str(path)
    return config


def make_model(config):
    torch.manual_seed(1806)
    return AutoModelForCausalLM.from_config(config)


def packed_batch(tail=False):
    tokens = [[4, 5, 6, 7, 8, 9, 10, 11]]
    if tail:
        tokens[0].append(2)
    ids = torch.tensor(tokens, dtype=torch.long)
    cu = torch.tensor([0, 5, 8], dtype=torch.int32)
    return {
        "input_ids": ids, "labels": ids.clone(),
        "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
        "max_length_q": 5, "max_length_k": 5,
    }


def make_fixture(path: Path, *, wide: bool = False) -> None:
    settings = {
        "n_routed_experts": 4, "rms_norm_eps": 1e-6, "index_topk": 8,
        "max_position_embeddings": 128, "engram_num_embeddings": [67],
    }
    if wide:
        settings.update(
            hidden_size=128, head_dim=512, qk_rope_head_dim=64, q_lora_rank=128, o_lora_rank=32,
            moe_intermediate_size=64, hc_mult=4, index_n_heads=32, index_head_dim=128,
            index_topk=512, sliding_window=128,
        )
    model = make_model(make_config(path, vocab_size=32, **settings))
    table = model.layers[1].engram.embed
    table.weight = torch.nn.Parameter(
        (torch.arange(67 * 4).reshape(67, 4) / 4096).bfloat16(),
        requires_grad=False,
    )
    model.save_pretrained(path, max_shard_size="32KB" if wide else "4KB")


def hf_tensors(directory: Path) -> dict[str, torch.Tensor]:
    index = json.loads((directory / HF_INDEX_FILE).read_text())["weight_map"]
    tensors = {key: value for name in set(index.values()) for key, value in load_file(directory / name).items()}
    assert tensors.keys() == index.keys()
    return tensors
