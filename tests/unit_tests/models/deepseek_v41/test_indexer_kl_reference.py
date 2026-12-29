"""Check Indexer KL supervision, configuration and attention targets."""

from types import SimpleNamespace

import pytest
import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from torchturbo.engine.config import EngineConfig
from torchturbo.models.deepseek_v41.attention import compressed_attention_target
from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import (
    DeepseekV41TextConfig,
)
from torchturbo.models.deepseek_v41.model import (
    TurboDeepseekV41ForCausalLM,
    bind_indexer_step_tokens,
)
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
from torchturbo.models.modules.moe.moe_utils import MoEAuxLossAutoScaler


@pytest.mark.parametrize("value", [-0.25, float("nan"), float("inf"), True, "0.25"])
def test_invalid_indexer_kl_coeff(value):
    with pytest.raises(ValueError, match="finite and non-negative"):
        DeepseekV41TextConfig(indexer_kl_loss_coeff=value)


def test_python_config_override_requires_valid_coefficient_and_fused_path(config):
    config.text_config.indexer_kl_loss_coeff = -1
    with pytest.raises(ValueError, match="finite and non-negative"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
            pytest.fail("Negative KL coefficient was accepted.")
    config.text_config.indexer_kl_loss_coeff = 0.25
    with pytest.raises(ValueError, match="fused sparse attention"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
            pytest.fail("KL was accepted without the fused path.")


def test_indexer_kl_training_requires_prepared_engine_inputs(config):
    config.text_config.indexer_kl_loss_coeff = 0.25
    native = DeepseekV41ForCausalLM(config).train()
    assert not native.layers[1].attn.indexer.wq_b.weight.requires_grad
    assert type(native(input_ids=torch.tensor([[4, 5]]))) is CausalLMOutputWithPast
    model = TurboDeepseekV41ForCausalLM(config).train()
    assert model.layers[1].attn.indexer.wq_b.weight.requires_grad
    with pytest.raises(ValueError, match="packed Engine SFT input"):
        model(input_ids=torch.tensor([[4, 5]]))


@pytest.mark.parametrize("coeff", [0.0, 0.25])
def test_reindex_requires_an_indexer_key_from_the_current_kv_source(config, coeff):
    text = config.text_config
    text.indexer_kl_loss_coeff = coeff
    text.index_source_layer_ids = [2]
    with pytest.raises(ValueError, match="layer 2 requires an Indexer key source with ratio 2"):
        DeepseekV41ForCausalLM(config)
    text.compress_ratios, text.kv_source_layer_ids = [2, 2, 2], [0, 1]
    text.index_source_layer_ids = [0, 2]
    with pytest.raises(ValueError, match="layer 2 requires an Indexer key source"):
        DeepseekV41ForCausalLM(config)
    text.index_source_layer_ids = [99]
    with pytest.raises(ValueError, match="index_source_layer_ids"):
        DeepseekV41ForCausalLM(config)


def test_attention_target_normalizes_across_compressed_keys_after_combining_heads():
    torch.manual_seed(222)
    query = torch.randn(1, 69, 2, 8, dtype=torch.bfloat16, requires_grad=True)
    original = torch.randn(1, 2, 8)
    compressed = torch.randn(1, 2, 8)
    sinks = torch.tensor([-2.0, 1.0])
    window = torch.zeros(1, 69, 1, dtype=torch.long)
    selected = torch.tensor([[[0, 1]]]).repeat(1, 69, 1)
    selected[:, 32] = -1
    selected[:, 64, 1] = -1
    result = compressed_attention_target(query, original, compressed, window, selected, sinks, 1.0)
    # Megatron CSA2 computes a window-plus-sink logsumexp for each head.
    with torch.no_grad():
        logits = query.float() @ compressed.transpose(-1, -2)
        logits.masked_fill_(selected.unsqueeze(2) < 0, -torch.inf)
        lse = torch.logaddexp(query.float() @ original[0, 0], sinks)
        mass = torch.logaddexp(lse, logits.logsumexp(dim=-1))
        expected = (logits - mass.unsqueeze(-1)).exp().sum(dim=2)
        expected /= expected.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    torch.testing.assert_close(result, expected)
    assert not result.requires_grad
    assert not result[:, 32].any()
    torch.testing.assert_close(result[0, 64], torch.tensor([1.0, 0.0]))


@pytest.mark.parametrize("sp", [1, 2, 4])
@pytest.mark.parametrize("supervised", [(0, 3, 8), (0, 0, 0)])
def test_indexer_autoscaler_applies_step_denominator_once(config, monkeypatch, sp, supervised):
    config.text_config.indexer_kl_loss_coeff = 0.25
    model = TurboDeepseekV41ForCausalLM(config).train()
    model.on_parallelized({"sp": {"sp_group": None, "sp_size": 1, "sp_rank": 0}})
    model.sequence_parallel = SimpleNamespace(size=sp)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(MoEAuxLossAutoScaler, "loss_scale", 1 / 3)

    # Split each local sum across two Indexer layers, including a prompt-only microbatch.
    model._attention_loss = lambda module, local_sum: local_sum

    def forward(self, *, logits, local_kl, attention_output_hook, **kwargs):
        for layer in self.layers[1:]:
            logits = attention_output_hook(layer.attn, logits, local_kl / 2)
        return CausalLMOutputWithPast(logits=logits)

    def compute_loss(model, inputs, return_outputs=False, **kwargs):
        assert kwargs["num_items_in_batch"] == max(sum(supervised), 1) * sp
        return model(**inputs).logits.sum()

    monkeypatch.setattr(DeepseekV41ForCausalLM, "forward", forward)
    engine = SimpleNamespace(backend=SimpleNamespace(compute_loss=compute_loss))
    bind_indexer_step_tokens(engine)
    bind_indexer_step_tokens(engine)
    indexer = torch.tensor(2.0, requires_grad=True)
    main = torch.tensor(5.0, requires_grad=True)
    for rows, num_labels in zip((5, 6, 9), supervised, strict=True):
        inputs = {"logits": main * num_labels, "local_kl": indexer * rows}
        loss = engine.backend.compute_loss(model, inputs, num_items_in_batch=torch.tensor(sum(supervised) * sp))
        assert loss.item() == 5.0 * num_labels
        loss.backward()
    assert main.grad.item() == sum(supervised)
    # FSDP averages the local contributions across the world.
    torch.testing.assert_close(indexer.grad / 4, torch.tensor(0.25 * (5 + 6 + 9) / max(1, sum(supervised))))
