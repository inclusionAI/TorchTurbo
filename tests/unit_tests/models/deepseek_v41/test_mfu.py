"""Check the FLOP breakdown on the same reduced model used for packed SFT."""

import pytest
from transformers import AutoModelForCausalLM

from torchturbo.engine.metrics.flops import ComputeProfile
from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.mfu import DeepseekV41Flops


@pytest.mark.parametrize("ratio", [1, 2])
def test_training_flops(config, ratio):
    text = config.text_config
    text.compress_ratios = [0, ratio, ratio]
    model = AutoModelForCausalLM.from_config(config)
    recipe = model.get_flops_class()(text, ComputeProfile(batch_size=1, seq_length=8))
    got = {part.name.split(" (")[0]: part.fwd_flops for part in recipe.components()}
    attn = model.layers[1].attn
    projections = (attn.wq_a, attn.wq_b, attn.wkv, attn.wo_a, attn.wo_b)
    # The fixture has 8 tokens, 2 heads, 4 window slots and 1 KV source.
    blocks = 8 // ratio
    assert got["attention/proj"] == 2 * 8 * 3 * sum(p.weight.numel() for p in projections)
    assert got["attention/scores-window"] == 4 * 8 * 2 * 4 * 8
    assert got["attention/scores-topk"] == 2 * 4 * 8 * 2 * (4 + blocks) * 8
    assert got["csa2/compressor"] == 2 * 8 * 16 * 8 * (1 if ratio == 1 else 2)
    assert got["csa2/indexer"] == 2 * 8 * (8 * 8 + 16 * 2 + 8 * blocks) + 2 * blocks * 8 * 4
    assert recipe.ffn_flops() == 2 * 8 * 16 * (3 * 8 * 3 + 2)
    assert got["ffn/moe"] == text.num_hidden_layers * recipe.ffn_flops()
    assert got["hc mixing"] == 3 * 2 * 2 * 8 * 32 * 8
    assert got["engram"] == 2 * 8 * 4 * 48
    assert got["logits"] == 2 * 8 * 16 * 16


def test_packed_flops_respect_sample_boundaries(config):
    def breakdown(lengths):
        profile = ComputeProfile(batch_size=1, seq_length=sum(lengths), seq_segments=lengths)
        return {c.name: c.fwd_flops for c in DeepseekV41Flops(config, profile).components()}

    # Two odd lengths must not combine their trailing tokens into another block.
    left, right = breakdown([3]), breakdown([5])
    assert breakdown([3, 5]) == {name: left[name] + right[name] for name in left}


def test_flash_sized_config_per_token_magnitude():
    # Per token, the 40 layers account for about 20B MoE, 10B projection,
    # and 3.3B attention score FLOPs. The other components add about 2.4B.
    config = DeepseekV41TextConfig(
        vocab_size=129280,
        hidden_size=5120,
        moe_intermediate_size=2304,
        num_hidden_layers=40,
        num_attention_heads=64,
        head_dim=512,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        n_routed_experts=384,
        num_experts_per_tok=6,
        n_shared_experts=1,
        sliding_window=128,
        compress_ratios=[0] + [2] * 39,
        kv_source_layer_ids=[1],
        index_source_layer_ids=[1],
        engram_layer_ids=[0, 5, 10],
    )
    recipe = DeepseekV41Flops(config, ComputeProfile(batch_size=1, seq_length=4096))
    total = sum(c.fwd_flops for c in recipe.components())
    per_token = total / 4096
    assert 35e9 < per_token < 37e9
