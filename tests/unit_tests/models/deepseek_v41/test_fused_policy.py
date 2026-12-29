"""Exercise model bindings through the public dispatcher on a meta model."""

import importlib
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from torchturbo.engine.config import EngineConfig, MixedPrecisionPolicy, OpsConfig
from torchturbo.models.deepseek_v41 import (
    DeepseekV41Config,
    TurboDeepseekV41ForCausalLM,
    attention,
    modeling_deepseek_v41,
    npu,
)
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.models.modules.attention.ulysses import patch_forward_for_sp_input_slicing
from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.ops import OpImplKind, OpPolicy
from torchturbo.parallel import FSDPParallelPlan


def _build(config, engine=None, sp_size=1):
    with TurboDeepseekV41ForCausalLM.init_context(config, engine or EngineConfig()), torch.device("meta"):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
        model.on_parallelized({"sp": {"sp_size": sp_size, "sp_group": None, "sp_rank": 0}})
    return model


@pytest.mark.parametrize("policy", [OpPolicy.AUTO, OpPolicy.NATIVE])
def test_packed_native_dispatch_matches_model(config, npu_dispatcher, policy):
    npu_dispatcher({}, policy=policy)
    with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig(ops=OpsConfig(policy=policy))):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]])
    cu = torch.tensor([0, 5, 8], dtype=torch.int32)

    def run():
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, cu_seq_lens_q=cu).logits
        logits.square().mean().backward()
        return logits.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    reference = run()
    model.on_parallelized({"sp": {"sp_size": 1, "sp_rank": 0, "sp_group": None}})
    layer = model.layers[1]
    assert layer.attn.inner_attention_ops.forward.__func__.func is attention.packed_inner_attention
    assert layer.attn.indexer._select_blocks.__func__ is attention.select_indexer_blocks
    assert layer.attn.compressor.forward.__func__ is attention.compress_csa2
    assert layer.hc_post.forward.__func__ is npu._mhc_post
    torch.testing.assert_close(run(), reference, atol=1e-6, rtol=1e-5)


def test_native_indexer_kl_is_differentiable(config, npu_dispatcher):
    torch.manual_seed(1806)
    config.text_config.indexer_kl_loss_coeff = 0.25
    npu_dispatcher({}, policy=OpPolicy.NATIVE)
    engine = EngineConfig(ops=OpsConfig(policy=OpPolicy.NATIVE))
    with TurboDeepseekV41ForCausalLM.init_context(config, engine):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
        model.on_parallelized({"sp": {"sp_size": 1, "sp_rank": 0, "sp_group": None}})
    out = model.train()(input_ids=torch.tensor([[4, 5, 6, 7, 8, 9]]), indexer_step_tokens=6)
    (out.logits.sum() * 0).backward()
    grads = [p.grad for p in model.layers[1].attn.indexer.parameters()]
    assert all(g is not None and g.isfinite().all() for g in grads)
    assert any(g.count_nonzero() for g in grads)


def test_custom_policy_rejects_missing_mla(config, npu_dispatcher):
    config.text_config.hidden_size, config.text_config.hc_mult = 1024, 4
    config.text_config.head_dim = 512
    npu_dispatcher({}, policy=OpPolicy.CUSTOM)
    with pytest.raises(RuntimeError, match="sparse_flash_mla"):
        _build(config, EngineConfig(ops=OpsConfig(policy=OpPolicy.CUSTOM)))


def test_native_policy_honors_explicit_override(config, npu_dispatcher):
    overrides = {"rms_norm": "test::rms_norm"}
    rms = Mock(side_effect=lambda x, gamma, eps: (x * gamma).to(x.dtype))
    npu_dispatcher({"rms_norm": rms}, overrides, policy=OpPolicy.NATIVE)
    model = _build(config, EngineConfig(ops=OpsConfig(policy=OpPolicy.NATIVE, overrides=overrides)))
    model.norm(torch.ones(1, 2, config.text_config.hidden_size, dtype=torch.bfloat16, device="meta"))
    rms.assert_called_once()
    assert model.layers[0].hc_post.forward.__func__ is npu._mhc_post
    assert model.sequence_parallel is None


def test_kl_override_requires_positive_coefficient(config, npu_dispatcher):
    overrides = {"sli_kl_loss": "test::sli_kl_loss"}
    npu_dispatcher({"sli_kl_loss": torch.mul}, overrides)
    with pytest.raises(ValueError, match="positive indexer_kl_loss_coeff"):
        _build(config, EngineConfig(ops=OpsConfig(overrides=overrides)))


@pytest.mark.parametrize("value", [[], ["rms_norm"]])
def test_legacy_fusion_list_is_ignored(config, npu_dispatcher, value):
    raw = config.to_dict()
    raw["text_config"]["npu_fused_ops"] = value
    with pytest.warns(FutureWarning, match="npu_fused_ops is retired"):
        restored = DeepseekV41Config.from_dict(raw)
    assert "npu_fused_ops" not in restored.to_dict()["text_config"]
    npu_dispatcher({"rms_norm": torch.mul})
    assert _build(restored).norm.forward.__func__ is npu._rms_norm


def test_missing_dispatcher_is_not_a_native_fallback(config, npu_dispatcher, monkeypatch):
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    with pytest.raises(RuntimeError, match="dispatcher is not configured"):
        _build(config)


def test_sp_requires_fused_mla_at_startup(config, npu_dispatcher):
    npu_dispatcher({})
    with pytest.raises(NotImplementedError, match="requires fused sparse attention"):
        _build(config, EngineConfig(parallel_plan=FSDPParallelPlan(sp_size=2)), sp_size=2)


def test_sp_honors_fused_mla_override_under_native_policy(config, npu_dispatcher):
    overrides = {"sparse_flash_mla": "test::sparse_flash_mla"}
    npu_dispatcher({"sparse_flash_mla": torch.add}, overrides, policy=OpPolicy.NATIVE)
    engine = EngineConfig(ops=OpsConfig(policy=OpPolicy.NATIVE, overrides=overrides))
    npu.validate_training(config.text_config, engine, sp_size=16)

    config.text_config.indexer_kl_loss_coeff = 0.25
    with pytest.raises(RuntimeError, match="sli_kl_loss"):
        npu.validate_training(config.text_config, engine, sp_size=16)


def test_explicit_mhc_override_requires_fixed_iterations(config, npu_dispatcher):
    config.text_config.hc_sinkhorn_iters = 5
    name = "mhc_pre_sinkhorn_premix"
    overrides = {name: f"test::{name}"}
    npu_dispatcher({name: torch.add}, overrides)
    with pytest.raises(ValueError, match="hc_sinkhorn_iters=20"):
        _build(config, EngineConfig(ops=OpsConfig(overrides=overrides)))


@pytest.mark.parametrize("iters", [10, 20])
def test_mhc_bindings(config, npu_dispatcher, iters):
    npu_dispatcher({"mhc_pre_sinkhorn_premix": torch.add, "mhc_post": torch.add})
    config.text_config.hc_sinkhorn_iters = iters
    model = _build(config)
    layer = model.layers[0]
    assert (layer._hc_pre.__func__ is npu._mhc_pre) == (iters == 20)
    assert layer.hc_post.forward.__func__ is npu._mhc_post
    if iters == 20:
        layer.hc_ffn_scale = torch.nn.Parameter(torch.empty(2, device="meta"))
        with pytest.raises(ValueError, match="incompatible parameter shapes in layer 0"):
            npu.apply_patches(model)


@pytest.mark.parametrize("missing", [None, "csa2_compressor", "sparse_flash_mla", "lightning_indexer_v2"])
def test_sparse_bindings_are_independent_of_provider(config, npu_dispatcher, missing):
    text = config.text_config
    text.head_dim, text.sliding_window, text.index_head_dim = 512, 128, 128
    ops = ("sparse_flash_mla", "csa2_compressor", "lightning_indexer_v2")
    npu_dispatcher({name: torch.add for name in ops if name != missing})
    model = _build(config)
    attn = model.layers[1].attn
    assert attn.inner_attention_ops.forward.__func__.func is attention.packed_inner_attention
    assert attn.compressor.forward.__func__ is attention.compress_csa2
    assert attn.indexer._select_blocks.__func__ is attention.select_indexer_blocks
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 2], dtype=torch.int32), 2)
    _, window = attn.pre_attention_ops._window_kv(torch.zeros(1, 2, 512), metadata)
    assert window is None


@pytest.mark.parametrize("as_module", [False, True])
def test_standalone_mla_installs_window_and_inner_with_legacy_plugin(config, npu_dispatcher, as_module):
    calls = []

    def legacy(q, kv, *args, cu_seq_lens_q, cu_seq_lens_ori_kv, cu_seq_lens_cmp_kv):
        assert cu_seq_lens_q.tolist() == cu_seq_lens_ori_kv.tolist() == [0, 3]
        assert cu_seq_lens_cmp_kv is None
        calls.append(q.shape)
        return q + kv

    class WrappedMLA(torch.nn.Module):
        def __call__(self, *args, **kwargs):
            with torch.profiler.record_function("wrapped_mla"):
                return super().__call__(*args, **kwargs)

    module = WrappedMLA()
    module.forward = legacy
    hook = Mock(return_value=None)
    module.register_forward_hook(hook)
    npu_dispatcher({"sparse_flash_mla": module if as_module else legacy})
    text = config.text_config
    text.head_dim, text.sliding_window = 512, 128
    text.num_hidden_layers, text.compress_ratios = 1, [0]
    text.kv_source_layer_ids, text.index_source_layer_ids = [], []
    text.engram_layer_ids, text.engram_num_embeddings = [], []
    model = TurboDeepseekV41ForCausalLM._from_config(config)
    model._bind_packed_attention(sp_group=None, sp_size=1, sp_rank=0)
    output = model(input_ids=torch.tensor([[4, 5, 6]]), cu_seq_lens_q=torch.tensor([0, 3], dtype=torch.int32))
    output.logits.sum().backward()
    assert calls == [(3, text.num_attention_heads, text.head_dim)]
    assert hook.call_count == int(as_module)
    assert model.layers[0].attn.wkv.weight.grad.isfinite().all()


def test_unpooled_compressor_gathers_projected_rows_before_trimming(config, npu_dispatcher, monkeypatch):
    text = config.text_config
    text.compress_ratios = [0, 1, 1]
    text.head_dim, text.sliding_window = 512, 128
    npu_dispatcher({"sparse_flash_mla": torch.add})
    with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
    module = model.layers[1].attn.compressor
    x = torch.randn(1, 8, text.hidden_size, requires_grad=True)
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 5, 7], dtype=torch.int32), 8)
    expected = module(x, metadata)
    gathered = []

    def gather(context, projected):
        gathered.append(projected.shape)
        return torch.cat((module.norm(module.wkv(x[:, :4])), projected), dim=1)

    monkeypatch.setattr(attention.SequenceParallelContext, "gather", gather)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        modeling_deepseek_v41.DeepseekV41ForCausalLM, "forward",
        lambda self, input_ids, position_ids: (self.embed(input_ids), position_ids),
    )
    ids = torch.arange(8)[None]
    sp = {"sp_size": 2, "sp_rank": 1, "sp_group": object()}
    expected_embeddings = model.embed(ids[:, 4:])
    patch_forward_for_sp_input_slicing(model.get_sequence_parallel_input_slicing_spec(), **sp)
    sliced_forward = model.forward
    model.on_parallelized({"sp": sp})
    assert model.forward is sliced_forward
    embeddings, positions = model(input_ids=ids, position_ids=ids)
    torch.testing.assert_close(embeddings, expected_embeddings)
    torch.testing.assert_close(positions, ids[:, 4:])
    actual = module(x[:, 4:], metadata)
    assert gathered == [(1, 4, text.head_dim)]
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(expected)
    params = (x, *module.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual, params, upstream),
                               torch.autograd.grad(expected, params, upstream), atol=1e-4, rtol=1e-4)


def test_fused_mla_reuses_projections_and_trains_all_valid_queries(config, monkeypatch, npu_dispatcher):
    text = config.text_config
    text.head_dim, text.sliding_window, text.index_head_dim = 512, 128, 128
    text.index_topk, text.indexer_kl_loss_coeff = 512, 0.25
    text.index_source_layer_ids, text.candidate_source_layer_id = [1, 2], 1
    ids = torch.tensor([[4, 5, 6, 7]])
    slots = torch.zeros((ids.numel(), 1, 1), dtype=torch.int32)
    pool = slots.new_zeros((ids.numel(), 1, text.candidate_topk_blocks))
    reindex = Mock(return_value=slots)
    kl = Mock(side_effect=lambda q, k, w, *args, **kwargs: q.float().sum() + k.float().sum() + w.sum())
    npu_dispatcher({
        "sparse_flash_mla": lambda q, *args, **kwargs: q,
        "lightning_indexer_v2": lambda *args, **kwargs: (slots, pool),
        "sparse_lightning_indexer": reindex,
        "sli_kl_loss": kl,
    })
    with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
        model.on_parallelized({"sp": {"sp_size": 1, "sp_group": None, "sp_rank": 0}})
    windows = Mock(wraps=attention.get_window_topk_idxs)
    monkeypatch.setattr(attention, "get_window_topk_idxs", windows)
    monkeypatch.setattr(modeling_deepseek_v41, "get_window_topk_idxs", windows)
    segments = torch.tensor([[1, 1, 2, 2]])
    reference = model.eval()(input_ids=ids, attention_mask=segments).logits
    empty = model.train()(input_ids=ids, attention_mask=torch.arange(1, 5)[None], indexer_step_tokens=1)
    windows.assert_not_called()
    params = [p for layer in model.layers[1:] for p in layer.attn.indexer.parameters()]
    assert all(g.count_nonzero() == 0 for g in torch.autograd.grad(empty.logits.sum(), params))
    reindex.reset_mock()

    projections = []
    for layer in model.layers[1:]:
        indexer = layer.attn.indexer
        for module in (layer.attn_norm, layer.attn.wq_a, indexer.wq_b, indexer.weights_proj):
            spy = Mock(wraps=module.forward)
            monkeypatch.setattr(module, "forward", spy)
            projections.append(spy)
    output = model(input_ids=ids, attention_mask=segments, indexer_step_tokens=1)
    reindex.assert_called_once()
    assert reindex.call_args.args[4] is pool
    # One supervised LM label, two queries with visible compressed blocks.
    probabilities = kl.call_args.args[4]
    torch.testing.assert_close(probabilities.flatten(), torch.tensor([0.0, 1.0, 0.0, 1.0]))
    assert "auxiliary_loss_sum" not in output
    for name in ("cu_seqlens_q", "cu_seqlens_k", "cmp_residual_k"):
        assert reindex.call_args.kwargs[name] is kl.call_args.kwargs[name]
    assert windows.call_count == 2
    for spy in projections:
        spy.assert_called_once()
    torch.testing.assert_close(output.logits, reference)
    # A zero incoming LM gradient leaves only the detached Indexer branch active.
    (output.logits.sum() * 0).backward()
    for name, param in model.named_parameters():
        if ".indexer." in name:
            assert param.grad is not None, name
        elif param.grad is not None:
            assert not param.grad.any(), name


@pytest.mark.parametrize("name", ["lightning_indexer_v2", "sparse_lightning_indexer"])
def test_plugin_and_native_share_block_ids(config, npu_dispatcher, name):
    text = config.text_config
    text.index_source_layer_ids, text.candidate_source_layer_id = [1, 2], 1
    text.candidate_block_size, text.candidate_topk_blocks = 2, 2
    native = npu_dispatcher({}).get_impl(name)
    plugin = Mock(side_effect=native)
    npu_dispatcher({name: plugin})
    with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
    model.on_parallelized({"sp": {"sp_size": 1, "sp_group": None, "sp_rank": 0}})
    ids = torch.tensor([[4, 5, 6, 7, 8, 9]])
    output = model(input_ids=ids, cu_seq_lens_q=torch.tensor([0, 6], dtype=torch.int32))
    plugin.assert_called_once()
    assert output.logits.isfinite().all()


@pytest.mark.parametrize("kind", [OpImplKind.CUSTOM, OpImplKind.NATIVE])
@pytest.mark.parametrize("native_norm", [False, True])
def test_dispatcher_plugins_reach_model_calls(config, npu_dispatcher, kind, native_norm):
    calls = []

    def rms(x, gamma, eps):
        calls.append("rms_norm")
        assert x.dtype == gamma.dtype == torch.float32
        return (x.float() * gamma).to(x.dtype)

    def mla(q, kv, *args, **kwargs):
        calls.append("sparse_flash_mla")
        assert kwargs["cu_seq_lens_q"].tolist() == [0, 2]
        return q + kv

    def pool(x, wkv, wgate, boundaries, num_blocks, head_dim):
        calls.append("csa2_compressor")
        return x[0, :num_blocks, :head_dim]

    targets = {"rms_norm": rms, "sparse_flash_mla": mla, "csa2_compressor": pool}
    overrides = {name: f"test::{name}" for name in targets}
    if native_norm:
        overrides["rms_norm"] = "torch_rms_norm"
    npu_dispatcher(targets, overrides, kind=kind)
    cfg = config.text_config
    cfg.hidden_size, cfg.head_dim, cfg.sliding_window = 1024, 128, 8
    model = _build(config, EngineConfig(mixed_precision=MixedPrecisionPolicy.FP32, ops=OpsConfig(overrides=overrides)))
    norm = model.norm.to_empty(device="cpu")
    compressor = model.layers[1].attn.compressor.to_empty(device="cpu")
    torch.nn.init.ones_(norm.weight)
    torch.nn.init.ones_(compressor.norm.weight)
    x = torch.ones(1, 2, 1024, dtype=torch.bfloat16, requires_grad=True)
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 2], dtype=torch.int32), 2)
    hidden = norm(x)[..., :cfg.head_dim]
    attention = model.layers[0].attn.inner_attention_ops(
        hidden.unsqueeze(2), hidden, None, None, None, torch.zeros(1), metadata=metadata,
    )
    latent = compressor(x, metadata)
    expected = ["sparse_flash_mla", "csa2_compressor"]
    assert calls == (expected if native_norm else ["rms_norm", *expected, "rms_norm"])
    assert latent.dtype == hidden.dtype == attention.dtype == torch.bfloat16
    (attention.sum() + latent.sum()).backward()
    assert x.grad.isfinite().all() and x.grad.count_nonzero()
    assert norm.weight.grad is not None and compressor.norm.weight.grad is not None


@pytest.mark.parametrize("limit,op", [(0.0, "swiglu"), (10.0, "gated_activation")])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("count", [0, 3])
def test_experts_use_grouped_activation(config, planned_moe, npu_dispatcher, limit, op, dtype, count):
    calls = []

    def plugin(x, **kwargs):
        assert x.numel() and x.dtype == dtype
        calls.append(x.shape)
        return dispatcher.get_impl(op, impl=f"torch_{op}")(x, **kwargs)

    dispatcher = npu_dispatcher({op: plugin}, {op: f"test::{op}"})
    config.text_config.swiglu_limit = limit
    native = modeling_deepseek_v41.DeepseekV41MoE(config.text_config, 0, vision_enabled=False)
    layer = planned_moe(native)
    assert type(layer.experts) is GroupedMLP
    x = torch.linspace(-16, 16, count * 16, dtype=dtype).reshape(count, 16).requires_grad_()
    probs = torch.full((count, 1), 0.37, requires_grad=True)
    gate, up = x.chunk(2, dim=-1)
    shared = layer.shared_experts._activate(gate, up)
    routed = layer.experts.activation_func_with_probs(x, probs)
    assert calls == ([x.shape, x.shape] if count else [])

    if limit:
        gate = gate.float().clamp(max=limit)
        up = up.float().clamp(-limit, limit)
    activation = (torch.nn.functional.silu(gate) * up).to(dtype)
    weighted = (activation * probs).to(dtype)
    torch.testing.assert_close(shared, activation, rtol=0, atol=0)
    torch.testing.assert_close(routed, weighted, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(shared.sum(), x),
        torch.autograd.grad(activation.sum(), x, retain_graph=True), rtol=0, atol=0,
    )
    torch.testing.assert_close(
        torch.autograd.grad(routed.sum(), (x, probs)),
        torch.autograd.grad(weighted.sum(), (x, probs)), rtol=0, atol=0,
    )
