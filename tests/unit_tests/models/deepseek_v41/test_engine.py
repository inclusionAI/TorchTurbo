"""Real Engine training, EP, and checkpoint comparisons for DeepSeek V4.1."""

import pytest
import torch
from transformers import AutoModelForCausalLM

from torchturbo.engine.checkpoint.layout import HF_MODEL_DIR

from .helpers import packed_batch


@pytest.mark.parametrize("saved_path", ["", "/old/model"])
def test_engram_uses_config_source_without_weights(config, model_path, tmp_path, saved_path, node_group):
    import json

    from torchturbo.engine import TorchTurboEngine
    from torchturbo.engine.config import EngineConfig
    from torchturbo.models.deepseek_v41 import DeepseekV41Config

    # Check a moved checkpoint before the Engine sees the config.
    (model_path / "config.json").write_text(json.dumps({**config.to_dict(), "_name_or_path": saved_path}))
    config = DeepseekV41Config.from_pretrained(model_path)
    assert config.name_or_path == str(model_path)
    model = TorchTurboEngine(EngineConfig()).build_model(
        str(tmp_path / "unused-weights"), init_kwargs={"config": config}, load_weights=False,
    )
    assert model.name_or_path == config.name_or_path
    assert model.engram_hash.token_map.numel() == config.text_config.vocab_size


@pytest.mark.parametrize("framework", ["lf", "swift"])
def test_trainer_binds_indexer_step_tokens(config, model_path, monkeypatch, npu_dispatcher, framework, node_group):
    from torchturbo import TorchTurboEngine, get_adapter
    from torchturbo.adapters.msswift import engine_registry

    previous = engine_registry.get_engine_or_none()
    try:
        engine = TorchTurboEngine()
        if framework == "lf":
            monkeypatch.setattr(get_adapter("llamafactory_v0"), "engine", engine)
        else:
            engine_registry.set_engine(engine)

        text = config.text_config
        text.head_dim, text.sliding_window, text.index_head_dim = 512, 128, 128
        text.index_topk, text.indexer_kl_loss_coeff = 512, 0.25
        AutoModelForCausalLM.from_config(config).save_pretrained(model_path, max_shard_size="64KB")
        npu_dispatcher({
            "sparse_flash_mla": lambda q, *args, **kwargs: q,
            "lightning_indexer_v2": lambda q, *args, **kwargs: (q.new_zeros((len(q), 1, 1), dtype=torch.int32), None),
            "sli_kl_loss": lambda q, k, w, *args, **kwargs: q.float().sum() + k.float().sum() + w.sum(),
        })
        model = engine.prepare_model(str(model_path)).train()
        received = []
        model.register_forward_pre_hook(
            lambda _, args, kwargs: received.append(kwargs["indexer_step_tokens"]), with_kwargs=True,
        )
        # The optimizer step includes additional microbatches.
        loss = engine.compute_loss(model, packed_batch(), num_items_in_batch=13)
        assert received == [13]
        loss.backward()
        grad = model.layers[1].attn.indexer.wq_b.weight.grad.to_local()
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0
    finally:
        engine_registry.set_engine(previous)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_engine_sp1_training_and_hf_conversion(model, model_path, tmp_path, chunked, checkpointed, node_group):
    from torchturbo.engine import TorchTurboEngine
    from torchturbo.engine.checkpoint.format import CheckpointFormat
    from torchturbo.engine.config import (
        ActivationCheckpointingConfig, EngineConfig, LossChunkConfig, MixedPrecisionPolicy,
    )

    model.save_pretrained(model_path, max_shard_size="1KB")
    engine = TorchTurboEngine(EngineConfig(
        mixed_precision=MixedPrecisionPolicy.FP32,
        loss_chunk=LossChunkConfig(enabled=chunked),
        activation_checkpointing=ActivationCheckpointingConfig(enabled=checkpointed),
    ))
    prepared = engine.prepare_model(str(model_path))
    optimizer = engine.prepare_optimizer(torch.optim.SGD, lr=0.01, weight_decay=0.0)
    ref_optim = torch.optim.SGD(model.parameters(), lr=0.01)

    for _ in range(2):
        optimizer.zero_grad()
        ref_optim.zero_grad()
        batch = packed_batch(tail=True)
        actual = engine.compute_loss(prepared, batch)
        expected = model(**model.on_prepare_inputs(batch)).loss
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        actual.backward()
        expected.backward()
        assert all(
            torch.isfinite(grad.to_local() if hasattr(grad, "to_local") else grad).all()
            for param in prepared.parameters() if (grad := param.grad) is not None
        )
        optimizer.step()
        ref_optim.step()

    saved_path = tmp_path / "hf"
    engine.save_model(prepared, str(saved_path), format=CheckpointFormat.HF)
    converted = AutoModelForCausalLM.from_pretrained(saved_path / HF_MODEL_DIR)
    assert converted.state_dict().keys() == model.state_dict().keys()
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(converted.state_dict()[name], expected, atol=2e-6, rtol=2e-5, msg=name)


def _training_worker(rank, world_size, mode, ep_size, model_path, workspace, ga=1):
    from datetime import timedelta
    import os
    from pathlib import Path
    import sys

    import torch.distributed as dist

    from torchturbo.engine import TorchTurboEngine
    from torchturbo.engine.checkpoint.format import CheckpointFormat
    from torchturbo.engine.config import EngineConfig, MixedPrecisionPolicy
    from torchturbo.parallel import FSDPParallelPlan

    run_root = Path(workspace)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group(
        "gloo", init_method=f"file://{run_root / mode}", rank=rank, world_size=world_size,
        timeout=timedelta(seconds=15 if mode == "ep-empty-compression" else 45),
    )
    try:
        torch.set_num_threads(1)
        precision = MixedPrecisionPolicy.BF16 if mode == "ep-empty-compression" else MixedPrecisionPolicy.FP32
        engine = TorchTurboEngine(EngineConfig(
            mixed_precision=precision,
            parallel_plan=FSDPParallelPlan(sp_size=1, ep_size=ep_size),
        ))
        model = engine.prepare_model(model_path)
        optimizer = engine.prepare_optimizer(torch.optim.AdamW, lr=0.001, weight_decay=0.0)
        scheduler = engine.prepare_lr_scheduler(torch.optim.lr_scheduler.StepLR, step_size=1, gamma=0.9)
        checkpoint_path = str(run_root / "checkpoint")
        if mode == "resume":
            engine.load_from_checkpoint(model, checkpoint_path)
            engine.load_optimizer_and_scheduler(model, optimizer, scheduler, checkpoint_path)
            assert scheduler.last_epoch == 2

        batch = packed_batch()
        if world_size == 2:
            spans = ((0, 1), (1, 8)) if mode == "ep-empty-compression" else ((0, 5), (5, 8))
            start, end = spans[rank]
            cu = torch.tensor([0, end - start], dtype=torch.int32)
            for key in ("input_ids", "labels"):
                batch[key] = batch[key][:, start:end].clone()
            batch.update(
                cu_seq_lens_q=cu, cu_seq_lens_k=cu,
                max_length_q=end - start, max_length_k=end - start,
            )

        block_counts = []
        if mode == "ep-empty-compression":
            from torch.distributed.tensor import DTensor, Shard

            compressor = model.layers[1].attn.compressor

            def record_compression(module, args, output):
                assert args[0].dtype == module.wkv.weight.dtype == module.wgate.weight.dtype == torch.bfloat16
                block_counts.append(output.size(1))

            compressor.register_forward_hook(record_compression)

        def step(*, record_expert_gradients=False):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(ga):
                loss = engine.compute_loss(model, batch, num_items_in_batch=6 * ga)
                assert torch.isfinite(loss)
                if mode == "ep-empty-compression":
                    assert block_counts == [0 if rank == 0 else 3]
                loss.backward()
            if mode == "ep-empty-compression":
                # The source compressor also runs during decoder recomputation.
                assert block_counts == ([0, 0] if rank == 0 else [3, 3])
                block_counts.clear()
            # The SFT adapters call this path before step; it also normalizes EP gradients.
            norm = engine.clip_grad_norm_(model.parameters(), max_norm=1.0)
            assert torch.isfinite(norm)
            if record_expert_gradients:
                expert_gradients = {}
                for layer_idx, layer in enumerate(model.layers):
                    experts = layer.ffn.experts
                    for name in ("fc1_linear.weight", "fc2_linear.weight"):
                        grad = experts.get_parameter(name).grad
                        logical = grad.full_tensor().detach().cpu().reshape(experts.num_local_experts, -1)
                        assert torch.isfinite(logical).all()
                        expert_gradients[f"{layer_idx}.{name}"] = logical
                torch.save(expert_gradients, run_root / f"{mode}-grad-rank{rank}.pt")
            optimizer.step()
            if mode == "ep-empty-compression":
                for param in (compressor.wkv.weight, compressor.wgate.weight):
                    state = optimizer.state[param]
                    for value in (param, param.grad, state["exp_avg"], state["exp_avg_sq"]):
                        assert isinstance(value, DTensor) and value.placements == (Shard(0),)
                        assert value.dtype == torch.float32 and torch.isfinite(value.to_local()).all()
                    assert torch.count_nonzero(param.grad.full_tensor())
            scheduler.step()

        if mode != "resume":
            step(record_expert_gradients=mode in {"ep1", "ep2"})
            step()
            if mode == "continuous":
                engine.save_model(model, checkpoint_path, format=CheckpointFormat.NATIVE)
                engine.save_optimizer_and_scheduler(model, optimizer, scheduler, checkpoint_path)
        if mode in {"continuous", "resume"}:
            step()
            assert scheduler.last_epoch == 3

        engine.save_model(model, str(run_root / f"{mode}-hf"), format=CheckpointFormat.HF)
    finally:
        dist.destroy_process_group()


def _assert_training_exports(root, first, second, *, atol, rtol):
    reference = AutoModelForCausalLM.from_pretrained(root / f"{first}-hf" / HF_MODEL_DIR)
    candidate = AutoModelForCausalLM.from_pretrained(root / f"{second}-hf" / HF_MODEL_DIR)
    assert reference.state_dict().keys() == candidate.state_dict().keys()
    for name, tensor in reference.state_dict().items():
        torch.testing.assert_close(candidate.state_dict()[name], tensor, atol=atol, rtol=rtol, msg=name)


@pytest.mark.parametrize("ga", [1, 2])
def test_ep1_ep2_training_update(model, model_path, tmp_path, ga):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("EP1/EP2 training requires real Gloo process groups.")
    model.save_pretrained(model_path, max_shard_size="1KB")
    for ep in (1, 2):
        mp.spawn(
            _training_worker, args=(2, f"ep{ep}", ep, str(model_path), str(tmp_path), ga), nprocs=2,
        )
    baseline = torch.load(tmp_path / "ep1-grad-rank0.pt", weights_only=True)
    ep0 = torch.load(tmp_path / "ep2-grad-rank0.pt", weights_only=True)
    ep1 = torch.load(tmp_path / "ep2-grad-rank1.pt", weights_only=True)
    assert baseline.keys() == ep0.keys() == ep1.keys()
    for name, full_gradient in baseline.items():
        restored = torch.cat([ep0[name], ep1[name]], dim=0)
        torch.testing.assert_close(restored, full_gradient, atol=3e-6, rtol=3e-5)
    _assert_training_exports(tmp_path, "ep1", "ep2", atol=2e-6, rtol=2e-5)


def test_dcp_fresh_process_resume(model, model_path, tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Fresh-process DCP requires real Gloo and FSDP2.")
    model.save_pretrained(model_path, max_shard_size="1KB")
    for mode in ("continuous", "resume"):
        mp.spawn(_training_worker, args=(1, mode, 1, str(model_path), str(tmp_path)), nprocs=1)
    _assert_training_exports(tmp_path, "continuous", "resume", atol=0, rtol=0)


def test_bf16_engine_preserves_decoder_side_input(config, model_path, node_group):
    from torch.distributed.tensor import DTensor

    from torchturbo.engine import TorchTurboEngine
    from torchturbo.engine.config import EngineConfig, MixedPrecisionPolicy
    from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import (
        DeepseekV41VisionConfig,
    )

    config.vision_config = DeepseekV41VisionConfig(
        num_hidden_layers=1, hidden_size=16, num_attention_heads=2, intermediate_size=16, patch_size=2,
    )
    torch.manual_seed(1806)
    AutoModelForCausalLM.from_config(config).save_pretrained(model_path, max_shard_size="8KB")
    engine = TorchTurboEngine(EngineConfig(mixed_precision=MixedPrecisionPolicy.BF16))
    model = engine.prepare_model(str(model_path))
    observed = []

    def capture(_layer, args):
        assert isinstance(model.vision.patch_embed.proj.weight, DTensor)
        assert isinstance(model.aligner.w1.weight, DTensor)
        observed.append((args[0].dtype, args[1].detach().clone()))

    with model.layers[2].register_forward_pre_hook(capture):
        loss = engine.compute_loss(model, packed_batch())
        loss.backward()

    assert len(observed) == 1
    stream_dtype, pre_mix = observed[0]
    assert stream_dtype is torch.bfloat16
    assert pre_mix.dtype is torch.float32
    assert torch.isfinite(pre_mix).all()
    assert torch.any(pre_mix != pre_mix.bfloat16().float())
    grad = model.layers[1].attn.compressor.wkv.weight.grad
    assert grad is not None and torch.isfinite(grad).all()


def test_one_rank_without_complete_compression_blocks(model, model_path, tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("The uneven compression case requires two Gloo ranks.")
    model.save_pretrained(model_path, max_shard_size="8KB")
    mp.spawn(
        _training_worker,
        args=(2, "ep-empty-compression", 2, str(model_path), str(tmp_path)),
        nprocs=2,
    )


@pytest.mark.parametrize("ignored", [False, True])
def test_bf16_head_projection_matches_chunked_loss(model, model_path, ignored, node_group):
    from unittest.mock import patch

    from torch.distributed.tensor import DTensor

    from torchturbo.engine import TorchTurboEngine
    from torchturbo.engine.config import EngineConfig, LossChunkConfig, MixedPrecisionPolicy

    model.save_pretrained(model_path, max_shard_size="8KB")
    results = []
    for chunked in (False, True):
        engine = TorchTurboEngine(EngineConfig(
            mixed_precision=MixedPrecisionPolicy.BF16,
            loss_chunk=LossChunkConfig(enabled=chunked, chunk_size=4),
        ))
        model = engine.prepare_model(str(model_path))
        head = model.get_lm_head()
        assert head.weight.dtype is torch.float32
        projections = []
        linear = torch.nn.functional.linear

        def observe(input, weight, bias=None):
            output = linear(input, weight, bias)
            if weight is head.weight:
                projections.append((input.numel() // input.size(-1), input.dtype, weight.dtype, output.dtype))
            return output

        # Chunked CE bypasses head.forward and calls linear directly.
        batch = packed_batch(tail=ignored)
        if ignored:
            batch["labels"][:, 1:5] = -100  # First shifted block and the padding tail are ignored.
        with patch("torch.nn.functional.linear", observe):
            loss = engine.compute_loss(model, batch)
        sizes = [4, 4, 1] if ignored else [4, 4]
        assert projections == [(n, *(torch.bfloat16,) * 3) for n in (sizes if chunked else [sum(sizes)])]
        assert loss.dtype is torch.float32
        loss.backward()
        gradient = head.weight.grad
        if isinstance(gradient, DTensor):
            gradient = gradient.full_tensor()
        results.append((loss.detach(), gradient.detach()))
    (full_loss, full_grad), (chunked_loss, chunked_grad) = results
    torch.testing.assert_close(chunked_loss, full_loss, atol=2e-6, rtol=0)
    torch.testing.assert_close(chunked_grad, full_grad, atol=3e-6, rtol=3e-5)
    assert full_grad.dtype is torch.float32


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_router_correction_bias_changes_selection_only(config, planned_moe, dtype):
    from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41MoE

    text = config.text_config
    text.num_experts_per_tok = 1
    native = DeepseekV41MoE(text, layer_idx=0, vision_enabled=False)
    router = planned_moe(native).router
    with torch.no_grad():
        native.gate.weight[0].fill_(0.5)
        native.gate.weight[1].fill_(-0.5)
        native.gate.bias.copy_(torch.tensor([0.0, 10.0]))
        router.weight.copy_(native.gate.weight)
        router.expert_bias.copy_(native.gate.bias)

    x = torch.ones(1, 2, text.hidden_size, dtype=dtype, requires_grad=True)
    probabilities, mask, indices, raw_logits = router(x)
    assert probabilities.dtype == raw_logits.dtype == torch.float32
    # Independent raw score for the expert selected by the correction bias.
    expected_logits = x.float() @ native.gate.weight.T
    torch.testing.assert_close(raw_logits, expected_logits)
    logits = expected_logits.flatten(0, 1)
    reference = torch.nn.functional.softplus(logits[:, 1]).sqrt() * text.routed_scaling_factor
    assert indices.tolist() == [[1], [1]]
    assert mask.tolist() == [[False, True], [False, True]]
    torch.testing.assert_close(probabilities[:, 1], reference, atol=2e-6, rtol=2e-5)
    actual_grads = torch.autograd.grad(probabilities.sum(), (x, router.weight))
    expected_grads = torch.autograd.grad(reference.sum(), (x, native.gate.weight))
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("scoring,normalize", [("sqrtsoftplus", True), ("sigmoid", True), ("softmax", False)])
def test_public_router_preserves_expert_weights_and_gradients(config, planned_moe, scoring, normalize):
    from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41MoE
    from torchturbo.models.modules.moe.router import TopKRouter

    text = config.text_config
    text.n_routed_experts = 3
    text.scoring_func, text.norm_topk_prob = scoring, normalize
    native = DeepseekV41MoE(text, layer_idx=0, vision_enabled=False)
    layer = planned_moe(native)
    assert type(layer.router) is TopKRouter
    assert layer.shared_experts is native.shared_experts
    layer.router.expert_bias.copy_(torch.tensor([0., -5., 5.]))
    logits = torch.tensor([[1., 3., -2.]], requires_grad=True)
    probs, mask, ids = layer.router.routing(logits)
    # Match weights to experts independently of the dispatch order.
    assert ids.sort(dim=-1).values.tolist() == [[0, 2]]
    assert mask.tolist() == [[True, False, True]]
    if scoring == "sqrtsoftplus":
        scores = torch.nn.functional.softplus(logits).sqrt()
    else:
        scores = logits.sigmoid() if scoring == "sigmoid" else logits.softmax(dim=-1)
    expected = scores[:, [0, 2]]
    if normalize:
        expected = expected / expected.sum(dim=-1, keepdim=True)
    expected = expected * text.routed_scaling_factor
    torch.testing.assert_close(probs[:, [0, 2]], expected, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(probs[:, 2].sum(), logits),
        torch.autograd.grad(expected[:, 1].sum(), logits), atol=0, rtol=0,
    )


@pytest.mark.parametrize("field,value", [
    ("gate_temp", 1.5), ("norm_topk_prob", False), ("scoring_func", "softmax"), ("routed_scaling_factor", 0.0),
])
def test_engine_rejects_incompatible_router_settings(config, field, value):
    from torchturbo.engine.config import EngineConfig
    from torchturbo.models.deepseek_v41 import TurboDeepseekV41ForCausalLM

    setattr(config.text_config, field, value)
    expected = "norm_topk_prob" if field == "scoring_func" else field
    with pytest.raises(ValueError, match=expected), TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
        pytest.fail("Incompatible checkpoint routing reached training.")


@pytest.mark.parametrize("options", [
    {"aux_loss_coeff": 0.1},
    {"z_loss_coeff": 0.2},
    {"token_dispatcher": "flex"},
    {"token_dispatcher": "flex", "virtual_expert_load_balance": True},
    {"mega_moe": {"enable": True}},
])
def test_engine_rejects_unsupported_moe_options(config, options):
    from torchturbo.engine.config import EngineConfig, MoEConfig
    from torchturbo.models.deepseek_v41 import TurboDeepseekV41ForCausalLM

    engine = EngineConfig(moe=MoEConfig(**options))
    with pytest.raises(ValueError) as error, TurboDeepseekV41ForCausalLM.init_context(config, engine):
        pytest.fail("Unsupported routing options passed startup.")
    for name in options:
        assert name in str(error.value)
