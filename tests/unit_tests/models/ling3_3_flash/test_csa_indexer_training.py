"""Training configuration and gradient isolation for the CSA indexer."""

import pytest
import torch

from .fixtures import make_variant_text_config, make_vlm_config


def test_config_validation_for_trainable_indexer_and_kl_coeff():
    with pytest.raises(ValueError, match="positive"):
        make_variant_text_config(indexer_trainable=True)
    with pytest.raises(ValueError, match="indexer_trainable=True"):
        make_variant_text_config(
            indexer_trainable=False, dsa_indexer_loss_coeff=0.5
        )
    with pytest.raises(NotImplementedError, match="dsa_global_kl_loss_coeff"):
        make_variant_text_config(
            indexer_trainable=True,
            dsa_indexer_loss_coeff=0.5,
            dsa_global_kl_loss_coeff=0.1,
        )
    with pytest.raises(ValueError, match="non-negative"):
        make_variant_text_config(
            indexer_trainable=True, dsa_indexer_loss_coeff=-0.1
        )


@pytest.mark.parametrize(
    "heads,index_heads,rank", [(32, 16, None), (64, 32, 8)], ids=["mla32-index16", "mla64-index32"],
)
def test_indexer_input_and_gradient_isolation(heads, index_heads, rank, monkeypatch):
    from torchturbo.models.ling3_3_flash import csa
    from torchturbo.models.ling3_3_flash.model import (
        TurboLing33FlashForConditionalGeneration,
    )
    from torchturbo.ops import OpDispatcher, OpPolicy, registry
    from torchturbo.runtime.cpu import CpuRuntime

    torch.manual_seed(531)
    model = TurboLing33FlashForConditionalGeneration(make_vlm_config(
        num_attention_heads=heads, num_key_value_heads=heads, q_lora_rank=rank,
        index_n_heads=index_heads, index_weighted_pooling=True, index_k_norm_type="layernorm",
        indexer_trainable=True, dsa_indexer_loss_coeff=0.1, index_topk=12,
    ))
    layer = model.model.layers[0].attention
    monkeypatch.setattr(csa, "ops", OpDispatcher(device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE))
    hidden = torch.randn(1, 24, layer.config.hidden_size, requires_grad=True)
    phases = torch.randn(1, 24, layer.qk_rope_head_dim // 2).repeat(1, 1, 2)
    seen = []
    layer.indexer.wq_b.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    aux = []

    def capture(output, loss):
        aux.append(loss)
        return output

    monkeypatch.setattr(csa.MoEAuxLossAutoScaler, "apply", capture)
    out = csa.csa_forward(layer, hidden, (phases.cos(), phases.sin()), None)[0]
    expected = hidden if rank is None else layer.q_a_layernorm(layer.q_a_proj(hidden))
    assert not seen[0].requires_grad
    torch.testing.assert_close(seen[0], expected[0])
    projections = [layer.q_proj.weight] if rank is None else [
        layer.q_a_proj.weight, layer.q_b_proj.weight]
    grads = torch.autograd.grad(aux[0], [layer.indexer.wq_b.weight, hidden, *projections],
                                allow_unused=True)
    assert grads[0].abs().sum() > 0 and all(g is None for g in grads[1:])
    assert all(g.abs().sum() > 0 for g in torch.autograd.grad(out.square().sum(), projections))


def test_dropout_and_missing_group():
    from torchturbo.models.ling3_3_flash import csa
    from torchturbo.models.ling3_3_flash.model import Ling33FlashMultiLatentAttention

    layer = Ling33FlashMultiLatentAttention(make_variant_text_config(), 0)
    x = torch.randn(1, 8, layer.config.hidden_size)
    phases = torch.ones(1, 8, layer.qk_rope_head_dim)
    layer.attention_dropout = 0.1
    with pytest.raises(NotImplementedError, match="attention_dropout"):
        csa.csa_forward(layer.train(), x, (phases, phases), None)
    layer.eval()
    with pytest.raises(ValueError, match="sp_group"):
        csa.csa_forward(layer, x, (phases, phases), None, sp_size=2,
                        cu_seq_lens_q=torch.tensor([0, 16], dtype=torch.int32))
