"""Fixed reduced text model and local tokenizer for L1 tests."""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from torchturbo.models.deepseek_v41 import DeepseekV41Config


@pytest.fixture
def model_path(tmp_path):
    model_dir = tmp_path / "source"
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3}
    vocab.update({f"word{i}": i for i in range(4, 16)})
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>",
    )
    tokenizer.save_pretrained(model_dir)
    return model_dir


@pytest.fixture
def config(model_path):
    config = DeepseekV41Config(text_config={
        "vocab_size": 16,
        "hidden_size": 16,
        "moe_intermediate_size": 8,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "head_dim": 8,
        "qk_rope_head_dim": 4,
        "q_lora_rank": 8,
        "o_lora_rank": 4,
        "o_groups": 1,
        "n_routed_experts": 2,
        "num_experts_per_tok": 2,
        "sliding_window": 4,
        "compress_ratios": [0, 2, 2],
        "kv_source_layer_ids": [1],
        "index_source_layer_ids": [1],
        "index_n_heads": 2,
        "index_head_dim": 4,
        "index_topk": 16,
        "hc_mult": 2,
        "engram_layer_ids": [1],
        "engram_num_embeddings": [64],
        "engram_max_ngram_size": 2,
        "engram_n_heads": 1,
        "engram_head_dim": 4,
        "engram_vocab_size": 17,
        "engram_compressed_vocab_size": 16,
        "max_position_embeddings": 64,
        "rope_scaling": {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32},
    })
    config._name_or_path = str(model_path)
    return config


@pytest.fixture
def model(config):
    torch.manual_seed(1806)
    return AutoModelForCausalLM.from_config(config)
