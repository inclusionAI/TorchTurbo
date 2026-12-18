"""Independent C08 reference for the PR82 joint-softmax target."""

import math

import pytest
import torch

from torchturbo.engine.config import EngineConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config
from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.model import TurboDeepseekV41ForCausalLM, supervised_queries
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM, compressed_attention_target
from torchturbo.models.deepseek_v41.npu import check_indexer_kl_config


@pytest.mark.parametrize("value", [-0.25, float("nan"), float("inf"), True, "0.25"])
def test_invalid_indexer_kl_coeff(value):
    with pytest.raises(ValueError, match="finite and non-negative"):
        DeepseekV41TextConfig(indexer_kl_loss_coeff=value)


def test_python_config_override_requires_valid_coefficient_and_fused_path():
    config = DeepseekV41Config()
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
    model = DeepseekV41ForCausalLM(config).train()
    with pytest.raises(ValueError, match="packed Engine SFT input"):
        model(input_ids=torch.tensor([[4, 5]]))


def test_query_supervision_shifts_only_within_samples():
    labels = torch.tensor([[-100, 4, -100, 5, -100, 6, 7]])
    segments = torch.tensor([[1, 1, 1, 2, 2, 2, 0]])
    assert supervised_queries(labels, segments).tolist() == [[True, False, False, False, True, False, False]]


def test_kl_requires_a_compatible_indexer_key_source():
    config = DeepseekV41TextConfig(
        num_hidden_layers=6, compress_ratios=[0, 2, 2, 2, 1, 1],
        kv_source_layer_ids=[1, 3, 4], index_source_layer_ids=[1, 3, 4, 5],
        index_head_dim=128, index_topk=512,
    )
    enabled = ("sparse_attention", "lightning_indexer")
    check_indexer_kl_config(config, enabled)
    config.index_source_layer_ids = [1, 3, 5]
    with pytest.raises(ValueError, match="layer 5 requires an Indexer key source with ratio 1"):
        check_indexer_kl_config(config, enabled)
    config.index_source_layer_ids = [99]
    with pytest.raises(ValueError, match="valid compressed index source layers"):
        check_indexer_kl_config(config, enabled)


def kl_reference(window_scores, compressed_scores, sink_scores, index_scores, selected, supervised):
    """Return the local token sum and denominator count before SP/GA reduction."""
    selectable = selected >= 0
    with torch.no_grad():
        compressed = compressed_scores.masked_fill(~selectable.unsqueeze(-2), -torch.inf)
        probabilities = torch.cat((window_scores, sink_scores, compressed), dim=-1).softmax(-1)
        target = probabilities[..., -selected.size(-1):].mean(dim=-2)
    target = target.masked_fill(~supervised.unsqueeze(-1), 0)
    # A query with no selected compressed blocks contributes a differentiable
    # zero. Avoid log_softmax over an entirely masked row.
    scores = index_scores.masked_fill(~selectable, -torch.inf)
    scores = torch.where(selectable.any(-1, keepdim=True), scores, 0.0)
    log_probs = scores.log_softmax(-1).masked_fill(~selectable, 0.0)
    return (torch.xlogy(target, target) - target * log_probs).sum(), supervised.sum()


def test_joint_softmax_target_keeps_attention_mass_and_detaches():
    window = torch.zeros(3, 1, 1, dtype=torch.float64, requires_grad=True)
    picked = torch.zeros(3, 1, 2, dtype=torch.float64, requires_grad=True)
    sink = torch.zeros(3, 1, 1, dtype=torch.float64, requires_grad=True)
    scores = torch.tensor([[0.0, math.log(3)], [0.0, 0.0], [0.0, 0.0]], requires_grad=True)
    indices = torch.tensor([[0, 1], [-1, -1], [2, -1]])
    supervised = torch.tensor([True, True, False])

    loss, count = kl_reference(window, picked, sink, scores, indices, supervised)
    # For the first query p=(1/4,1/4), y=(1/4,3/4).
    torch.testing.assert_close(loss, torch.tensor(-math.log(3) / 4, dtype=torch.float64))
    assert count.item() == 2
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[-0.125, 0.125], [0, 0], [0, 0]]))
    assert all(value.grad is None for value in (window, picked, sink))


def test_token_sums_partition_across_sp_shards_and_unequal_microbatches():
    torch.manual_seed(1806)
    window = torch.rand(8, 2, 3)
    picked = torch.rand(8, 2, 2)
    sink = torch.rand(8, 2, 1)
    initial_scores = torch.randn(8, 2)
    selected = torch.tensor([[0, 1], [0, -1], [-1, -1], [0, 1]] * 2)
    supervised = torch.tensor([True, False, True, False, True, True, True, False])
    spans = (slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8))

    expected_scores = initial_scores.clone().requires_grad_()
    loss, count = kl_reference(window, picked, sink, expected_scores, selected, supervised)
    (loss / count).backward()

    actual_scores = initial_scores.clone().requires_grad_()
    parts = [kl_reference(
        window[span], picked[span], sink[span], actual_scores[span], selected[span], supervised[span],
    ) for span in spans]
    assert [local_count.item() for _, local_count in parts] == [1, 1, 2, 1]
    for local_sum, _ in parts:
        (local_sum / count).backward()
    torch.testing.assert_close(actual_scores.grad, expected_scores.grad)


def test_model_attention_target_matches_joint_denominator():
    query = torch.zeros(1, 2, 2, 8, requires_grad=True)
    original = torch.zeros(1, 2, 8)
    compressed = torch.zeros(1, 2, 8)
    window = torch.tensor([[[0], [-1]]])
    selected = torch.tensor([[[0, 1], [-1, -1]]])
    result = compressed_attention_target(query, original, compressed, window, selected, torch.zeros(2), 1.0)
    torch.testing.assert_close(result, torch.tensor([[[0.25, 0.25], [0.0, 0.0]]]), rtol=0, atol=0)
    assert not result.requires_grad
