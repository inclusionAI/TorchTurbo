"""Small CPU configuration shared by local and distributed Hybrid tests."""

from torchturbo.models.bailing_hybrid.configuration_bailing_moe_v3 import BailingMoeV3Config


def hybrid_config(num_heads: int) -> BailingMoeV3Config:
    return BailingMoeV3Config(
        vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=4,
        qk_nope_head_dim=2, qk_rope_head_dim=2, kv_lora_rank=4, v_head_dim=4,
        num_experts=2, num_experts_per_tok=1, n_group=1, topk_group=1,
        moe_intermediate_size=8, moe_shared_expert_intermediate_size=8,
        pad_token_id=31, eos_token_id=1, layer_group_size=1, use_cache=False,
        num_nextn_predict_layers=num_heads, attn_implementation="eager",
    )
