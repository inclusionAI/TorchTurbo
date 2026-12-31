"""SP CSA indexer selection tests."""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch

from torchturbo.models.ling3_3_flash import csa
from torchturbo.models.ling3_3_flash.csa import Ling33FlashCompressedSparseIndexer
from torchturbo.models.ling3_3_flash.model import Ling33FlashMultiLatentAttention

from .fixtures import make_variant_text_config


def test_pooling_indices_track_mutations_and_views():
    cu = torch.tensor([0, 4, 12, 16])
    pooled = csa._pooling_indices(cu, 4, cu.device)
    assert pooled[0].tolist() == [0, 4, 8, 12]
    assert csa._pooling_indices(cu.view(-1), 4, cu.device) is pooled
    cu[1] = 3
    starts, members = csa._pooling_indices(cu, 4, cu.device)
    assert starts.tolist() == [3, 7, 12]
    assert csa._pooling_indices(cu[:-1], 4, cu.device)[0].tolist() == [3, 7]
    assert members.tolist() == [[3, 4, 5, 6], [7, 8, 9, 10], [12, 13, 14, 15]]


@pytest.fixture
def native_ops(monkeypatch):
    from torchturbo.ops import OpDispatcher, OpPolicy, registry
    from torchturbo.runtime.cpu import CpuRuntime

    monkeypatch.setattr(csa, "ops", OpDispatcher(
        device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE
    ))


@pytest.mark.parametrize("path", ["eager", "frozen", "trainable"])
def test_interior_padding_isolates_runs(native_ops, path):
    torch.manual_seed(127)
    train_indexer = path == "trainable"
    config = make_variant_text_config(
        indexer_trainable=train_indexer, dsa_indexer_loss_coeff=0.1 if train_indexer else 0,
    )
    attn = Ling33FlashMultiLatentAttention(config, layer_idx=0).float()
    hidden = torch.randn(1, 10, config.hidden_size, requires_grad=True)
    phases = torch.randn(1, 10, config.qk_rope_head_dim)
    rope = (phases.cos(), phases.sin())
    mask = torch.tensor([[1] * 4 + [0] * 2 + [1] * 4])
    packed = torch.tensor([[1] * 4 + [0] * 2 + [2] * 4])

    def run(labels):
        if path == "frozen":
            return csa.csa_forward(attn, hidden, rope, labels)[0]
        return attn(hidden, rope, labels)[0]

    out = run(mask)
    torch.testing.assert_close(out[:, 6:], run(packed)[:, 6:])
    grad, = torch.autograd.grad(out[:, 6:].sum(), hidden)
    assert grad[:, 6:].count_nonzero() and not grad[:, :6].count_nonzero()


def test_trainable_indexer_matches_standard_eager(native_ops):
    torch.manual_seed(129)
    config = make_variant_text_config(indexer_trainable=True, dsa_indexer_loss_coeff=0.1)
    layer = Ling33FlashMultiLatentAttention(config, layer_idx=0).train()
    hidden = torch.randn(1, 24, config.hidden_size)
    phase = torch.randn(1, 24, config.qk_rope_head_dim)
    rope = phase.cos(), phase.sin()
    cu = torch.tensor([0, 5, 24], dtype=torch.int32)

    with torch.no_grad():
        expected, weights, _ = layer(hidden, rope, None, cu_seq_lens_q=cu)
        assert weights is not None

    actual, weights, _ = layer(hidden, rope, None, cu_seq_lens_q=cu)
    assert weights is None
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert layer._last_indexer_kl_loss > 0
    assert layer.indexer.wq_b.weight.grad.count_nonzero()


def test_eager_packed_mask_matches_independent_samples():
    torch.manual_seed(128)
    config = make_variant_text_config()
    layer = Ling33FlashMultiLatentAttention(config, layer_idx=0).float().eval()
    hidden = torch.randn(1, 10, config.hidden_size, requires_grad=True)
    phase = torch.randn(1, 10, config.qk_rope_head_dim)
    rope = phase.cos(), phase.sin()
    cu = torch.tensor([0, 3, 8], dtype=torch.int32)

    # Packed boundaries take precedence over the all-valid padding mask.
    out, weights, _ = layer(hidden, rope, torch.ones(1, 10), cu_seq_lens_q=cu)
    for first, last in pairwise(cu.tolist()):
        sample = slice(first, last)
        expected = layer(hidden[:, sample], tuple(t[:, sample] for t in rope), None)[0]
        torch.testing.assert_close(out[:, sample], expected)
    assert not weights[..., 3:8, :3].count_nonzero()
    assert not weights[..., 8:, :].count_nonzero()
    grad, = torch.autograd.grad(out[:, 3:8].sum(), hidden)
    assert grad[:, 3:8].count_nonzero() and not grad[:, :3].count_nonzero()


@pytest.mark.parametrize("train_indexer", [False, True])
def test_csa_reads_boundaries_once_until_mutated(native_ops, monkeypatch, train_indexer):
    config = make_variant_text_config(
        indexer_trainable=train_indexer, dsa_indexer_loss_coeff=0.1 if train_indexer else 0,
    )
    layer = Ling33FlashMultiLatentAttention(config, layer_idx=0).train()
    hidden = torch.randn(1, 16, config.hidden_size)
    phase = torch.randn(1, 16, config.qk_rope_head_dim)
    rope = phase.cos(), phase.sin()
    cu = torch.tensor([0, 4, 14], dtype=torch.int32)
    reads = []
    tolist = torch.Tensor.tolist

    def count_reads(tensor):
        if tensor.data_ptr() == cu.data_ptr():
            reads.append(tensor.shape)
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", count_reads)
    csa.csa_forward(layer, hidden, rope, None, cu_seq_lens_q=cu)
    csa.csa_forward(layer, hidden, rope, None, cu_seq_lens_q=cu.view(-1))
    assert len(reads) == 1
    cu[1] = 3
    updated = csa.csa_forward(layer, hidden, rope, None, cu_seq_lens_q=cu)[0]
    assert len(reads) == 2
    fresh = csa.csa_forward(layer, hidden, rope, None, cu_seq_lens_q=cu.clone())[0]
    torch.testing.assert_close(updated, fresh)


@pytest.mark.parametrize("forward", [csa.csa_forward, Ling33FlashMultiLatentAttention.forward])
def test_indexer_kl_across_mode_changes(native_ops, forward):
    config = make_variant_text_config(indexer_trainable=True, dsa_indexer_loss_coeff=0.1)
    layer = Ling33FlashMultiLatentAttention(config, layer_idx=0).float()
    hidden = torch.randn(1, 16, config.hidden_size, requires_grad=True)
    phases = torch.randn(1, 16, config.qk_rope_head_dim)
    rope = phases.cos(), phases.sin()
    cu = torch.tensor([0, 1, 14], dtype=torch.int32)
    with torch.inference_mode():
        expected = forward(layer, hidden, rope, None, cu_seq_lens_q=cu)[0]
        assert layer._last_indexer_kl_loss is None
    actual = forward(layer, hidden, rope, None, cu_seq_lens_q=cu)[0]
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert layer._last_indexer_kl_loss is not None
    assert layer.indexer.wk.weight.grad is not None
    with torch.no_grad():
        forward(layer, hidden, rope, None, cu_seq_lens_q=cu)
    assert layer._last_indexer_kl_loss is None

    forward(layer, hidden, rope, None, cu_seq_lens_q=cu)
    assert layer._last_indexer_kl_loss is not None
    forward(layer.eval(), hidden, rope, None, cu_seq_lens_q=cu)
    assert layer._last_indexer_kl_loss is None


def _q_indexer_input(config, hidden_states: torch.Tensor, seed: int) -> torch.Tensor:
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    if config.q_lora_rank is None:
        return hidden
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        hidden.shape[0], config.q_lora_rank, generator=generator, dtype=hidden.dtype
    )


def _gathered_indexer_state(
    indexer: Ling33FlashCompressedSparseIndexer,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1]).detach()
    parts = [
        indexer.wk(hidden),
        cos.reshape(-1, cos.shape[-1]),
        sin.reshape(-1, sin.shape[-1]),
    ]
    if indexer.wk_gate is not None:
        parts.insert(1, indexer.wk_gate(hidden))
    return torch.cat(parts, dim=-1)


@pytest.mark.parametrize("sp_size", [2, 4, 8, 16])
@pytest.mark.parametrize(
    "variant,weighted,heads,boundaries",
    [
        ("base", False, 2, [0, 3, 14, 25]),
        ("non_interleave", True, 16, [0, 3, 17, 30]),
        ("q_lora", False, 32, [0, 3, 17, 30]),
        ("realistic", True, 32, [0, 3, 14, 25]),
    ],
)
def test_csa_indexer_sp_selects_only_local_queries(
    monkeypatch, native_ops, sp_size, weighted, variant, heads, boundaries
):
    torch.manual_seed(101 + sp_size + int(weighted) + len(variant))
    config = make_variant_text_config(variant, index_weighted_pooling=weighted, index_n_heads=heads)
    indexer = Ling33FlashCompressedSparseIndexer(config)
    hidden_states = torch.randn(1, 32, config.hidden_size)
    q_indexer_input = _q_indexer_input(config, hidden_states, seed=17)
    phases = torch.randn(1, 32, config.qk_rope_head_dim // 2).repeat(1, 1, 2)
    cos, sin = phases.cos(), phases.sin()
    cu_seq_lens = torch.tensor(boundaries, dtype=torch.int32)

    # Read complete blocks from the standard eager Indexer visibility mask.
    expected_segments = torch.zeros(32, dtype=torch.long)
    for label, (start, stop) in enumerate(pairwise(cu_seq_lens.tolist()), 1):
        expected_segments[start:stop] = label
    masked = (expected_segments[:, None] != expected_segments[None, :]) | expected_segments[:, None].eq(0)
    keep = indexer(
        hidden_states, q_indexer_input[None], cos, sin,
        indexer.cache_features(hidden_states, cos, sin), masked[None, None],
    )[0]
    expected_blocks = torch.full((32, indexer.budget), -1, dtype=torch.int32)
    for start, stop in pairwise(cu_seq_lens.tolist()):
        end = stop - (stop - start) % indexer.ratio
        for row in range(start, stop):
            blocks = keep[row, start:end].reshape(-1, indexer.ratio).all(-1).nonzero().flatten()
            expected_blocks[row, :len(blocks)] = blocks.int()
    counts = expected_blocks.ge(0).sum(1, dtype=torch.int32)
    full_state = _gathered_indexer_state(indexer, hidden_states, cos, sin)
    calls = []

    def gather(tensor, tensor_parallel_output_grad=True, group=None, **_kwargs):
        assert group == "csa-sp"
        assert tensor_parallel_output_grad is False
        calls.append(tensor)
        return full_state

    monkeypatch.setattr(csa, "gather_from_sequence_parallel_region", gather)
    local_length = hidden_states.shape[1] // sp_size
    for rank in range(sp_size):
        shard = slice(rank * local_length, (rank + 1) * local_length)
        ids, actual_counts, student = csa.csa_indexer_forward(
            indexer, hidden_states[:, shard], q_indexer_input[shard].unsqueeze(0),
            (cos[:, shard], sin[:, shard]), cu_seq_lens, query_offset=shard.start,
            sp_group="csa-sp", sp_size=sp_size,
        )
        assert student is None
        torch.testing.assert_close(ids, expected_blocks[shard])
        torch.testing.assert_close(actual_counts, counts[shard])
        torch.testing.assert_close(calls[-1], full_state[shard])
    assert len(calls) == sp_size


def test_csa_indexer_sp_rejects_wrong_q_input_width():
    config = make_variant_text_config("q_lora")
    indexer = Ling33FlashCompressedSparseIndexer(config)
    hidden_states = torch.randn(1, 8, config.hidden_size)
    phases = torch.randn(1, 8, config.qk_rope_head_dim // 2).repeat(1, 1, 2)
    cos, sin = phases.cos(), phases.sin()
    with pytest.raises(ValueError, match="q_indexer_input channel count"):
        csa.csa_indexer_forward(
            indexer,
            hidden_states,
            hidden_states,
            (cos, sin),
            torch.tensor([0, 8]),
        )


def test_csa_sp_forward_requires_cu_seq_lens():
    config = make_variant_text_config("realistic")
    attention = Ling33FlashMultiLatentAttention(config, layer_idx=0).float()
    hidden_states = torch.randn(1, 8, config.hidden_size)
    phases = torch.randn(1, 8, config.qk_rope_head_dim // 2).repeat(1, 1, 2)
    cos, sin = phases.cos(), phases.sin()
    with pytest.raises(NotImplementedError, match="cu_seq_lens_q"):
        csa.csa_forward(
            attention,
            hidden_states,
            (cos, sin),
            None,
            sp_group=None,
            sp_size=2,
            sp_rank=0,
        )


@pytest.mark.parametrize("mask", [[0] * 8, [1, 1, 1, 0, 2, 2, 0, 0]])
def test_no_complete_blocks_preserve_zero_indexer_gradients(native_ops, mask):
    config = make_variant_text_config(
        indexer_trainable=True, dsa_indexer_loss_coeff=0.1, index_weighted_pooling=True,
    )
    layer = Ling33FlashMultiLatentAttention(config, 0)
    hidden = torch.randn(1, 8, config.hidden_size, requires_grad=True)
    phases = torch.randn(1, 8, config.qk_rope_head_dim)
    rope = (phases.cos(), phases.sin())
    labels = torch.tensor([mask])
    with torch.no_grad():
        expected = layer(hidden, rope, labels)[0]
    out = csa.csa_forward(layer, hidden, rope, labels)[0]
    torch.testing.assert_close(out, expected)
    assert layer._last_indexer_kl_loss == 0
    out.sum().backward()
    for name, param in layer.indexer.named_parameters():
        assert param.grad is not None and not param.grad.count_nonzero(), name
