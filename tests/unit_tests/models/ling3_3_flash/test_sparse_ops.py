"""Numerical and dispatcher contracts for portable packed sparse operators."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from torchturbo.logging import get_logger
from torchturbo.ops import OpDispatcher, OpPolicy, registry
from torchturbo.ops.providers.npu import csa as npu_csa
from torchturbo.runtime.cpu import CpuRuntime
from torchturbo.runtime.npu import NpuRuntime


@pytest.fixture
def dispatcher():
    return OpDispatcher(device_runtime=CpuRuntime(), registry=registry,
                        default_policy=OpPolicy.NATIVE)


def test_packed_indexer_preserves_topk_order_for_kl_and_sorts_gbsa_blocks(dispatcher):
    # The first sample has no complete block. The third begins at global block 2.
    cu = torch.tensor([0, 1, 5, 12])
    q = torch.ones(14, 1, 1, requires_grad=True)
    k = torch.tensor([[1.], [2.], [3.], [1.], [5.]], requires_grad=True)
    w = torch.ones(14, 1, requires_grad=True)
    ids, counts, student = dispatcher.csa_indexer(
        q, k, w, cu, query_offset=0, block_size=2, topk=2, train_indexer=True,
    )
    assert ids[[0, 4, 11, 12, 13]].tolist() == [[-1, -1], [0, 1], [0, 2], [-1, -1], [-1, -1]]
    assert counts.tolist() == [0, 0, 1, 1, 2, 0, 1, 1, 2, 2, 2, 2, 0, 0]
    student_q, student_k, student_w, indices = student
    assert indices.dtype == torch.int32 and not indices.requires_grad
    assert indices.tolist() == [
        [-1, -1],
        [-1, -1], [0, -1], [0, -1], [1, 0],
        [-1, -1], [0, -1], [0, -1], [0, 1], [0, 1], [2, 0], [2, 0],
        [-1, -1], [-1, -1],
    ]
    assert dispatcher.get_impl("csa_indexer").op_spec().impl_name == "torch_csa_indexer"
    assert student_q is q and student_k is k and student_w is w


@pytest.mark.parametrize("heads", [16, 32])
def test_npu_indexer_adapter(monkeypatch, heads):
    marker = object()
    ids = torch.tensor([[[-1]], [[0]], [[-1]], [[-1]], [[-1]], [[0]], [[0]]])

    def metadata(q_heads, k_heads, dim, topk, **kw):
        assert (q_heads, k_heads, dim, topk) == (heads, 1, 128, 1)
        assert (kw["batch_size"], kw["max_seqlen_q"], kw["max_seqlen_k"]) == (2, 5, 1)
        return marker

    def indexer(q, k, w, topk, **kw):
        assert kw["metadata"] is marker and topk == 1
        assert q.dtype == k.dtype == torch.bfloat16 and w.dtype == torch.float32
        assert kw["layout_q"] == kw["layout_k"] == "TND"
        assert (kw["mask_mode"], kw["cmp_ratio"], kw["return_value"]) == (3, 4, 0)
        for name, values in packed.items():
            assert kw[name].dtype == torch.int32 and torch.equal(kw[name], values)
        return ids, None

    packed = {
        "cu_seqlens_q": torch.tensor([0, 2, 7]),
        "cu_seqlens_k": torch.tensor([0, 1, 2]),
        "cmp_residual_k": torch.tensor([0, 1]),
    }
    kernels = SimpleNamespace(lightning_indexer_metadata=metadata, lightning_indexer=indexer)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=kernels))
    dispatcher = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, default_policy=OpPolicy.CUSTOM)
    # The first local query is the third token of the first sample.
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected scalar read")):
        result, _, _ = dispatcher.csa_indexer(
            torch.ones(7, heads, 128), torch.ones(2, 128), torch.ones(7, heads, dtype=torch.bfloat16),
            torch.tensor([0, 4, 9]), query_offset=2, block_size=4, topk=1,
        )
    torch.testing.assert_close(result, ids[:, 0].int())


def test_npu_csa_indexer_masks_unused_slots_and_keeps_kl_order(monkeypatch):
    calls = []

    def indexer(q, k, w, topk, **kwargs):
        calls.append(topk)
        assert kwargs["cu_seqlens_q"].tolist() == [0, 3, 5]
        assert kwargs["cu_seqlens_k"].tolist() == [0, 2, 3]
        assert kwargs["cmp_residual_k"].tolist() == [0, 0]
        # CANN may pad with zero, also the first valid block of each sample.
        return torch.tensor([[[0, 0]], [[0, 0]], [[1, 0]], [[0, 0]], [[0, 0]]]), None

    kernels = SimpleNamespace(lightning_indexer_metadata=lambda *args, **kwargs: None,
                              lightning_indexer=indexer)
    monkeypatch.setattr(npu_csa, "_load_ops", lambda: kernels)
    dispatcher = OpDispatcher(
        device_runtime=NpuRuntime(), registry=registry, overrides={"csa_indexer": "npu_csa_indexer"},
    )
    q, k, w = torch.ones(6, 1, 1), torch.ones(3, 1), torch.ones(6, 1)
    cu = torch.tensor([0, 4, 5, 7])
    ids, counts, student = dispatcher.csa_indexer(
        q, k, w, cu, query_offset=1, block_size=2, topk=2, train_indexer=True,
    )
    assert calls == [2]
    assert ids.tolist() == [[0, -1], [0, -1], [0, 1], [-1, -1], [-1, -1], [0, -1]]
    assert counts.tolist() == [1, 1, 2, 0, 0, 1]
    assert student[-1].tolist() == [[0, -1], [0, -1], [1, 0], [-1, -1], [-1, -1], [0, -1]]

    dispatcher.csa_indexer(q, k, w, cu, query_offset=1, block_size=2, topk=2, impl="torch_csa_indexer")
    dispatcher.csa_indexer(q, k, w, cu, query_offset=7, block_size=2, topk=2)
    assert calls == [2]


def test_native_selection_and_npu_kl_share_token_order(dispatcher, monkeypatch):
    # Start inside sample 2, skip a short sample and finish on padding.
    torch.manual_seed(74)
    cu = torch.tensor([0, 4, 13, 14, 20, 21])
    q = torch.rand(15, 2, 4, dtype=torch.bfloat16, requires_grad=True)
    k = torch.rand(9, 4, dtype=torch.bfloat16, requires_grad=True)
    w = torch.rand(15, 2, requires_grad=True)
    target = torch.rand(15, 2).softmax(-1)
    rows = torch.tensor([*range(6), *range(7, 13)])
    calls = []

    def metadata(heads, kv_heads, dim, topk, **kwargs):
        assert (heads, kv_heads, dim, topk) == (2, 1, 4, 2)
        assert (kwargs["batch_size"], kwargs["max_seqlen_q"], kwargs["max_seqlen_k"]) == (2, 6, 4)
        return 123

    def packed_kl(query, keys, weights, indices, teacher, **kwargs):
        calls.append(kwargs["cmp_ratio"])
        assert kwargs["metadata"] == 123
        assert kwargs["cu_seqlens_q"].tolist() == [0, 6, 12]
        assert kwargs["cu_seqlens_k"].tolist() == [0, 4, 7]
        assert kwargs["cmp_residual_k"].tolist() == [1, 0]
        torch.testing.assert_close(query, q[rows])
        torch.testing.assert_close(keys, k[2:, None])
        torch.testing.assert_close(weights, w[rows])
        torch.testing.assert_close(indices, student[-1][rows, None])
        torch.testing.assert_close(teacher, target[rows, None])
        with torch.enable_grad():
            x, y, z = [t.detach().requires_grad_() for t in (query, keys, weights)]
            ids = indices[:, 0].long().clone()
            ids[6:] += 4
            dots = x.float() @ y[ids, 0].float().transpose(1, 2)
            scores = (dots.relu() * z[..., None]).sum(1, keepdim=True)
            pred = scores.masked_fill(indices < 0, -1e30).softmax(-1)
            loss = -(teacher.masked_fill(indices < 0, 0) * pred.clamp_min(1e-10).log()).sum()
            return (*torch.autograd.grad(loss, (x, y, z)), pred)

    kernels = SimpleNamespace(
        sparse_lightning_indexer_kl_loss_grad_metadata=metadata,
        sparse_lightning_indexer_kl_loss_grad=packed_kl,
    )
    monkeypatch.setattr(npu_csa, "_load_ops", lambda: kernels)
    mixed = OpDispatcher(
        device_runtime=NpuRuntime(), registry=registry,
        overrides={"csa_indexer": "torch_csa_indexer", "csa_indexer_kl_loss": "npu_csa_indexer_kl_loss"},
    )
    _, _, student = mixed.csa_indexer(q, k, w, cu, query_offset=7, block_size=2, topk=2, train_indexer=True)
    expected = dispatcher.csa_indexer_kl_loss(*student, target, cu, query_offset=7, block_size=2)
    actual = mixed.csa_indexer_kl_loss(*student, target, cu, query_offset=7, block_size=2)
    torch.testing.assert_close(actual, expected)
    inputs = q, k, w
    torch.testing.assert_close(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs))

    empty = mixed.csa_indexer_kl_loss(*student, target, cu, query_offset=21, block_size=2)
    assert calls == [2] and empty.item() == 0
    assert all(not grad.count_nonzero() for grad in torch.autograd.grad(empty, inputs))


def test_attention_packed_forward_and_all_input_gradients(dispatcher):
    torch.manual_seed(31)
    values = [torch.randn(*shape, requires_grad=True) for shape in [(6, 2, 5), (7, 1, 5)]]
    q, k = values
    ids = torch.tensor([[0, -1], [0, -1], [0, 1], [-1, -1], [0, -1], [0, -1]], dtype=torch.int32)
    out = dispatcher.csa_attention(
        q, k, ids, ids.ge(0).sum(-1, dtype=torch.int32), torch.tensor([0, 4, 7]),
        query_offset=1, softmax_scale=0.7, value_dim=3, block_size=2,
    )
    refs = [x.detach().clone().requires_grad_() for x in values]
    rq, rk = refs
    rows = []
    for qa, qb, ka, kb in [(0, 3, 0, 4), (3, 6, 4, 7)]:
        for row in range(qa, qb):
            end = ka + row - qa + (kb - ka) - (qb - qa) + 1
            logits = (rq[row] @ rk[ka:end,0].T) * 0.7
            rows.append(logits.softmax(-1) @ rk[ka:end,0,:3])
    expected = torch.stack(rows)
    torch.testing.assert_close(out, expected)
    grads = torch.autograd.grad(out.square().sum(), values)
    reference_grads = torch.autograd.grad(expected.square().sum(), refs)
    for actual, reference in zip(grads, reference_grads):
        torch.testing.assert_close(actual, reference)


def test_kl_forward_gradients_and_detached_teacher(dispatcher):
    torch.manual_seed(409)
    q = torch.randn(4, 3, 5, requires_grad=True)
    k = torch.randn(6, 5, requires_grad=True)
    w = torch.randn(4, 3, requires_grad=True)
    ids = torch.tensor([[2, 0, -1], [1, 2, 3], [-1, -1, -1], [4, 0, 2]], dtype=torch.int32)
    target = torch.rand(4, 3).softmax(-1).requires_grad_()
    loss = dispatcher.csa_indexer_kl_loss(
        q, k, w, ids, target, torch.tensor([0, 24]), query_offset=20, block_size=4,
    )

    # Compute the KL over valid slots only, including a fully masked row.
    terms = []
    for row, slots in enumerate(ids):
        valid = slots >= 0
        if not valid.any():
            continue
        scores = ((q[row] @ k[slots[valid]].T).relu() * w[row, :, None]).sum(0)
        teacher = target[row, valid].detach()
        terms.append((teacher * (teacher.log() - scores.log_softmax(-1))).sum())
    expected = torch.stack(terms).sum()
    torch.testing.assert_close(loss, expected)
    dq, dk, dw, teacher_grad = torch.autograd.grad(loss, (q, k, w, target), allow_unused=True)
    assert teacher_grad is None
    for actual, reference in zip((dq, dk, dw), torch.autograd.grad(expected, (q, k, w)), strict=True):
        assert actual.count_nonzero()
        torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)


def test_explicit_impl_must_match_the_csa_entry_point(dispatcher):
    q, k, w = torch.ones(2, 1, 1), torch.ones(1, 1), torch.ones(2, 1)
    cu = torch.tensor([0, 2])
    with pytest.raises(RuntimeError, match="registered for op 'generic_block_sparse_attention'"):
        dispatcher.csa_indexer(
            q, k, w, cu, query_offset=0, block_size=2, topk=1, impl="torch_generic_block_sparse_attention",
        )


def test_native_fp32_math_is_unchanged_by_autocast(dispatcher):
    q = torch.ones(1, 1, 1)
    k = torch.tensor([1.0, 1.001]).reshape(2, 1, 1)
    w = torch.ones(1, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ids, _, _ = dispatcher.csa_indexer(
            q, k[:, 0], w, torch.tensor([0, 2]), query_offset=1, block_size=1, topk=1,
        )
    # BF16 would round both scores to 1, changing this close TopK decision.
    assert ids.item() == 1

    torch.manual_seed(72)
    inputs = [torch.randn(*shape, requires_grad=True) for shape in
              [(2, 2, 3), (3, 1, 3), (2, 2), (2, 2, 2), (3, 1, 2)]]
    q, k, w, qr, kr = inputs
    ids = torch.tensor([[[0, 1]], [[1, 2]]], dtype=torch.int32)
    target = torch.tensor([[[0.2, 0.8]], [[0.7, 0.3]]])

    def evaluate():
        cu = torch.tensor([0, 3])
        kl = dispatcher.csa_indexer_kl_loss(
            q, k[:, 0], w, ids[:, 0], target[:, 0], cu, query_offset=1, block_size=1,
        )
        out = dispatcher.csa_attention(
            torch.cat((q, qr), -1), torch.cat((k, kr), -1), ids[:, 0],
            torch.tensor([2, 2], dtype=torch.int32), cu,
            query_offset=1, softmax_scale=0.7, value_dim=3, block_size=1,
        )
        return kl, out

    expected_kl, expected_out = evaluate()
    expected_grads = torch.autograd.grad(expected_kl + expected_out.square().sum(), inputs)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual_kl, actual_out = evaluate()
    actual_grads = torch.autograd.grad(actual_kl + actual_out.square().sum(), inputs)
    torch.testing.assert_close(actual_kl, expected_kl, rtol=0, atol=0)
    torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_empty_selection_zero_anchors_do_not_read_large_values(dispatcher):
    inputs = [torch.full(shape, 2e38, requires_grad=True) for shape in [(2, 2, 3), (2, 1, 3)]]
    q, k = inputs
    ids = torch.empty(2, 1, 0, dtype=torch.int32)
    out = dispatcher.csa_attention(
        q, k, torch.zeros(2, 1, dtype=torch.int32), torch.zeros(2, dtype=torch.int32),
        torch.tensor([0, 2]), query_offset=0, softmax_scale=1.0, value_dim=2, block_size=1,
    )
    assert torch.equal(out, torch.zeros_like(out))
    for grad in torch.autograd.grad(out.sum(), inputs):
        assert torch.equal(grad, torch.zeros_like(grad))

    w = torch.full((2, 2), 2e38, requires_grad=True)
    loss = dispatcher.csa_indexer_kl_loss(
        q, k[:, 0], w, ids[:, 0], torch.empty(2, 0), torch.tensor([0, 2]), query_offset=0, block_size=1,
    )
    assert loss.item() == 0
    for grad in torch.autograd.grad(loss, (q, k, w)):
        assert torch.equal(grad, torch.zeros_like(grad))


@pytest.mark.parametrize("heads", [32, 64])
def test_teacher_reduces_heads_before_pooling(dispatcher, heads):
    torch.manual_seed(91)
    q = torch.randn(4, heads, 12, requires_grad=True)
    k = torch.randn(2055, 1, 12)
    # Skip one complete block and reverse the selected slots. The last three
    # queries also see a partial tail that only enters the softmax.
    slots = torch.arange(512, 0, -1).repeat(4, 1)
    slots[0, -1] = -1
    actual = dispatcher.csa_kl_target(
        q, k, slots, torch.tensor([0, 2055]), query_offset=2051,
        block_size=4, value_dim=8, softmax_scale=0.25,
    )
    assert not actual.requires_grad and actual.dtype == torch.float32
    for i, blocks in enumerate(slots):
        valid = blocks >= 0
        full = (blocks[valid, None] * 4 + torch.arange(4)).flatten()
        tokens = torch.cat((full, torch.arange(2052, 2052 + i)))
        logits = q[i].detach() @ k[tokens, 0].T
        probs = (logits * 0.25).softmax(-1).mean(0)
        pooled = probs[:len(full)].view(-1, 4).amax(-1)
        torch.testing.assert_close(actual[i, valid], pooled / pooled.sum(), atol=1e-7, rtol=1e-5)
        assert not actual[i, ~valid].count_nonzero()


def test_npu_indexers_require_metadata(monkeypatch):
    kernels = SimpleNamespace(
        lightning_indexer=pytest.fail, sparse_lightning_indexer_kl_loss_grad=pytest.fail,
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=kernels))
    auto = OpDispatcher(device_runtime=NpuRuntime(), registry=registry)
    strict = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, default_policy=OpPolicy.CUSTOM)
    for op in ("csa_indexer", "csa_indexer_kl_loss"):
        assert auto.get_impl(op).op_spec().impl_name == f"torch_{op}"
        with pytest.raises(RuntimeError, match="unavailable"):
            strict.get_impl(op)


def test_npu_teacher_requires_gather_even_with_fusion(monkeypatch):
    package = f"{npu_csa.__package__}._kernels"
    monkeypatch.setitem(sys.modules, f"{package}._csa_kl_target", SimpleNamespace(fused_kl_target=pytest.fail))
    monkeypatch.setitem(sys.modules, f"{package}._csa_kl_gather", None)
    auto = OpDispatcher(device_runtime=NpuRuntime(), registry=registry)
    assert auto.get_impl("csa_kl_target").op_spec().impl_name == "torch_csa_kl_target"
    with pytest.raises(RuntimeError, match="unavailable"):
        auto.get_impl("csa_kl_target", impl="npu_csa_kl_target")


@pytest.mark.parametrize("selection", ["auto", "custom", "impl", "override"])
def test_npu_teacher_rejects_unsupported_layout(monkeypatch, selection):
    package = f"{npu_csa.__package__}._kernels"
    monkeypatch.setitem(sys.modules, f"{package}._csa_kl_gather", SimpleNamespace(gather_pair=pytest.fail))
    name = "npu_csa_kl_target"
    ops = OpDispatcher(
        device_runtime=NpuRuntime(), registry=registry,
        default_policy=OpPolicy.CUSTOM if selection == "custom" else OpPolicy.AUTO,
        overrides={"csa_kl_target": name} if selection == "override" else {},
    )
    impl = name if selection == "impl" else None
    q, k = torch.zeros(1, 64, 576), torch.zeros(4, 1, 576)
    cu = torch.tensor([0, 4])
    kwargs = {"query_offset": 3, "block_size": 4, "value_dim": 512, "softmax_scale": 1 / 24, "impl": impl}
    with pytest.raises(ValueError, match="topk=512"):
        ops.csa_kl_target(q, k, torch.zeros(1, 1, dtype=torch.int32), cu, **kwargs)
    oversized = k[:1].expand(2**22, -1, -1)
    with pytest.raises(ValueError, match="32-bit"):
        ops.csa_kl_target(q, oversized, torch.zeros(1, 512, dtype=torch.int32), cu, **kwargs)


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("has_fused", [True, False])
def test_npu_teacher_maps_local_blocks_and_tail_to_absolute_tokens(
    dispatcher, monkeypatch, caplog, heads, has_fused,
):
    torch.manual_seed(155)
    cu = torch.tensor([0, 3, 12, 14, 21])
    q = torch.randn(16, heads, 576)
    k = torch.randn(22, 1, 576)
    slots = torch.full((16, 512), -1, dtype=torch.int32)
    slots[:6, 0] = 0
    slots[4:6, :2] = torch.tensor([1, 0])
    slots[11:15, 0] = 0
    rows = torch.tensor([*range(6), *range(8, 15)])
    kwargs = {"query_offset": 6, "block_size": 4, "value_dim": 512, "softmax_scale": 1 / 24}
    expected = dispatcher.csa_kl_target(q, k, slots, cu, **kwargs)
    first = torch.full((13, 512), -1, dtype=torch.int32)
    first[:4, 0] = 3
    first[4:6, :2] = torch.tensor([7, 3])
    first[9:, 0] = 14
    tail = torch.full((13, 3), -1, dtype=torch.int32)
    for row, end in enumerate([*range(7, 13), *range(15, 22)]):
        size = (end - (3 if row < 6 else 14)) % 4
        tail[row, :size] = torch.arange(end - size, end)
    calls = []

    def fused(qa, qr, ka, kr, starts, tokens, scale):
        calls.append("fused")
        torch.testing.assert_close(torch.cat((qa, qr), -1), q[rows])
        torch.testing.assert_close(torch.cat((ka, kr), -1), k[:, 0])
        torch.testing.assert_close(starts, first)
        torch.testing.assert_close(tokens, tail)
        assert scale == kwargs["softmax_scale"]
        return expected[rows]

    def gather(ka, kr, starts, tokens):
        calls.append("gather")
        assert ka.is_contiguous() and kr.is_contiguous()
        torch.testing.assert_close(starts, first.clamp_min(0))
        torch.testing.assert_close(tokens, tail.clamp_min(0))
        full = (starts[..., None] + torch.arange(4)).flatten(1)
        ids = torch.cat((full, tokens), dim=1)
        return ka[ids], kr[ids]

    package = f"{npu_csa.__package__}._kernels"
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(npu_csa, "logger", get_logger(__name__))
    fusion = SimpleNamespace(fused_kl_target=fused) if has_fused else None
    monkeypatch.setitem(sys.modules, f"{package}._csa_kl_target", fusion)
    monkeypatch.setitem(sys.modules, f"{package}._csa_kl_gather", SimpleNamespace(gather_pair=gather))
    npu = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, default_policy=OpPolicy.CUSTOM)
    result = npu.csa_kl_target(q, k, slots, cu, **kwargs)
    torch.testing.assert_close(result, expected)
    padded = npu.csa_kl_target(q, k, slots, cu, **{**kwargs, "query_offset": 21})
    assert not padded.count_nonzero()
    assert calls == (["fused"] if heads == 32 and has_fused else ["gather"])
    if heads == 32 and not has_fused:
        npu.csa_kl_target(q, k, slots, cu, **kwargs)
        assert caplog.text.count("falling back to gather_pair") == 1
    else:
        assert "falling back to gather_pair" not in caplog.text
