from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch.utils.checkpoint import checkpoint

from torchturbo.models.glm5_next import Glm5NextConfig, Glm5NextForConditionalGeneration, npu


def test_reentrant_mhc_uses_fused_pre_twice(monkeypatch):
    device = SimpleNamespace(type="npu")
    hidden = Mock(device=device, dtype=torch.bfloat16, ndim=4, shape=(1, 2, 4, 128))
    weight, bias, scale = [
        Mock(device=device, shape=shape, requires_grad=False)
        for shape in ((24, 512), (24,), (3,))
    ]
    layer = Mock(training=True, hc_mult=4, hc_sinkhorn_iters=20)
    dispatcher = Mock(overrides={"mhc_pre_sinkhorn_premix": "npu_mhc_pre_sinkhorn_premix"})
    monkeypatch.setattr(npu, "get_ops", lambda: dispatcher)
    fused = Mock()
    monkeypatch.setattr(npu, "ops", fused)

    def forward(x):
        value = x.square()
        hidden.requires_grad = value.requires_grad
        fused.mhc_pre_sinkhorn_premix.return_value = (value, value, value, None)
        return npu.npu_mhc_pre(layer, hidden, weight, bias, scale)[0]

    x = torch.ones(1, 2, 4, 4, requires_grad=True)
    checkpoint(forward, x, use_reentrant=True).sum().backward()
    assert fused.mhc_pre_sinkhorn_premix.call_count == 2
    layer._glm5_reference_pre.assert_not_called()


def test_packed_loss_ignores_sample_starts_and_padding():
    config = Glm5NextConfig(
        text_config=dict(
            num_hidden_layers=1, hidden_size=16, intermediate_size=32, vocab_size=32,
            pad_token_id=0, linear_num_heads=2, linear_head_dim=8, kda_backend="torch",
        ),
        vision_config=dict(depth=0, hidden_size=16, num_heads=2, out_hidden_size=16),
    )
    model = Glm5NextForConditionalGeneration(config)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
    labels = torch.tensor([[1, 2, 3, 4, -100, 6, 0, 0]])
    cu = torch.tensor([0, 2, 3, 6], dtype=torch.int32)
    output = model(input_ids=tokens, labels=labels, cu_seq_lens_q=cu, cu_seq_lens_k=cu)
    expected = torch.nn.functional.cross_entropy(output.logits[0, [0, 4]], labels[0, [1, 5]])
    torch.testing.assert_close(output.loss, expected)
