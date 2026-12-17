"""Verify the shared-slot contract at a SWA boundary."""

import torch

from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Attention


def test_window_attention_does_not_consume_preceding_csa_slots(config):
    config.text_config.compress_ratios = [0, 2, 0]
    config.text_config.index_source_layer_ids = [1]
    attn = DeepseekV41Attention(config.text_config, 2)
    attn.init_weights(0.02)
    hidden_states = torch.randn(1, 5, config.text_config.hidden_size)
    mask = torch.ones(1, 5, dtype=torch.long)
    pos = torch.arange(5).unsqueeze(0)
    compressed = torch.randn(1, 2, config.text_config.head_dim, requires_grad=True)
    indices = torch.tensor([[[-1, -1], [0, -1], [0, -1], [0, 1], [0, 1]]])
    output, new_topk = attn(hidden_states, compressed, None, indices, None, mask, pos)
    reference, _ = attn(hidden_states, None, None, None, None, mask, pos)
    torch.testing.assert_close(output, reference, atol=0, rtol=0)
    assert new_topk is None
    assert torch.autograd.grad(output.sum(), compressed, allow_unused=True)[0] is None
