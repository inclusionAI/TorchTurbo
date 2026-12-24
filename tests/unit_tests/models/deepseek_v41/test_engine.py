"""Real Engine training, EP, and checkpoint comparisons for DeepSeek V4.1."""

import pytest
import torch
from transformers import AutoModelForCausalLM

from torchturbo.engine.checkpoint.layout import HF_MODEL_DIR

from .test_native import packed_batch


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_engine_sp1_training_and_hf_conversion(
    model, model_path, tmp_path, monkeypatch, chunked, checkpointed,
):
    import sys

    import torch.distributed as dist

    from torchturbo.engine import TorchTurboEngine
    from torchturbo.engine.checkpoint.format import CheckpointFormat
    from torchturbo.engine.config import (
        ActivationCheckpointingConfig, EngineConfig, LossChunkConfig, MixedPrecisionPolicy,
    )

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("The CPU Engine case requires Gloo and real FSDP2.")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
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
    finally:
        dist.destroy_process_group()


def _training_worker(rank, world_size, mode, ep_size, model_path, workspace):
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
            model.layers[1].attn.compressor.register_forward_hook(
                lambda _module, _args, output: block_counts.append(output.size(1)),
            )

        def step(*, record_expert_gradients=False):
            optimizer.zero_grad(set_to_none=True)
            loss = engine.compute_loss(model, batch, num_items_in_batch=6)
            assert torch.isfinite(loss)
            if mode == "ep-empty-compression":
                assert block_counts == [0 if rank == 0 else 3]
            loss.backward()
            if mode == "ep-empty-compression":
                # The source compressor also runs during decoder recomputation.
                assert block_counts == ([0, 0] if rank == 0 else [3, 3])
                block_counts.clear()
            # The SFT adapters call this path before step; it also normalizes EP gradients.
            norm = engine.backend.clip_grad_norm_(model.parameters(), max_norm=1.0)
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


def test_ep1_ep2_training_update(model, model_path, tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("EP1/EP2 training requires real Gloo process groups.")
    model.save_pretrained(model_path, max_shard_size="1KB")
    for ep in (1, 2):
        mp.spawn(
            _training_worker, args=(2, f"ep{ep}", ep, str(model_path), str(tmp_path)), nprocs=2,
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


def test_bf16_engine_preserves_decoder_side_input(model, model_path, tmp_path, monkeypatch):
    import sys

    import torch.distributed as dist

    from torchturbo.engine import TorchTurboEngine
    from torchturbo.engine.config import EngineConfig, MixedPrecisionPolicy

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("BF16 Engine validation requires real FSDP2 and Gloo.")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'bf16'}", rank=0, world_size=1)
    try:
        model.save_pretrained(model_path, max_shard_size="1KB")
        engine = TorchTurboEngine(EngineConfig(mixed_precision=MixedPrecisionPolicy.BF16))
        model = engine.prepare_model(str(model_path))
        observed = []

        def capture(_layer, args):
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
    finally:
        dist.destroy_process_group()


def _bf16_compressor_worker(rank, model_path, rendezvous, checkpointed):
    from datetime import timedelta
    import os
    import sys

    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Shard

    from torchturbo.engine import TorchTurboEngine
    from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig, MixedPrecisionPolicy

    from .reference_csa2 import torch_csa2

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        torch.set_num_threads(1)
        engine = TorchTurboEngine(EngineConfig(
            mixed_precision=MixedPrecisionPolicy.BF16,
            activation_checkpointing=ActivationCheckpointingConfig(enabled=checkpointed),
        ))
        model = engine.prepare_model(model_path)
        layer = model.layers[1]
        compressor = layer.attn.compressor
        parameters = (compressor.wkv.weight, compressor.wgate.weight)
        optimizer = engine.prepare_optimizer(torch.optim.AdamW, lr=1e-4, weight_decay=0.0, foreach=False)
        for param in parameters:
            assert any(value is param for group in optimizer.param_groups for value in group["params"])

        def check_shard(value):
            assert isinstance(value, DTensor) and value.dtype is torch.float32
            assert value.placements == (Shard(0),)
            assert value.to_local().size(0) * dist.get_world_size() == value.size(0)

        for param in parameters:
            check_shard(param)
        reference_master = [p.full_tensor().detach().clone().requires_grad_() for p in parameters]
        adamw_reference = torch.optim.AdamW(reference_master, lr=1e-4, weight_decay=0.0, foreach=False)
        observations, upstream = [], []

        def trace(module, args, output):
            assert args[0].dtype is module.norm.weight.dtype is torch.bfloat16
            for expected, actual in zip(reference_master, (module.wkv.weight, module.wgate.weight), strict=True):
                assert actual.dtype is torch.bfloat16 and not isinstance(actual, DTensor)
                torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
            if not observations:
                output.register_hook(lambda gradient: upstream.append(gradient.detach()))
            observations.append((args[0].detach(), module.norm.weight.detach().clone(), output.detach()))

        batch = packed_batch()
        batch["input_ids"][0, 0] += rank
        with compressor.register_forward_hook(trace):
            loss = engine.compute_loss(model, batch)
            assert len(observations) == 1
            loss.backward()
        assert len(observations) == 1 + int(checkpointed)
        if checkpointed:
            torch.testing.assert_close(observations[1], observations[0], rtol=0, atol=0)
        x, norm, actual = observations[0]
        (dy,) = upstream
        expected, _ = torch_csa2(x, *(p.bfloat16() for p in reference_master), norm, (5, 3),
                                 compressor.norm.variance_epsilon)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected.backward(dy)
        for param, master in zip(parameters, reference_master, strict=True):
            dist.all_reduce(master.grad, op=dist.ReduceOp.SUM)
            master.grad.div_(dist.get_world_size())
            check_shard(param.grad)
            assert torch.count_nonzero(master.grad)
            torch.testing.assert_close(param.grad.full_tensor(), master.grad, rtol=0, atol=0)

        optimizer.step()
        adamw_reference.step()
        for param, master in zip(parameters, reference_master, strict=True):
            check_shard(param)
            assert torch.any(param.full_tensor() != master.detach().bfloat16().float())
            torch.testing.assert_close(param.full_tensor(), master, rtol=0, atol=0)
            for state in ("exp_avg", "exp_avg_sq"):
                tensor = optimizer.state[param][state]
                check_shard(tensor)
                torch.testing.assert_close(tensor.full_tensor(), adamw_reference.state[master][state], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("checkpointed", [False, True])
def test_bf16_fsdp_compressor_uses_effective_weights_and_sharded_adamw(
    model, model_path, tmp_path, checkpointed,
):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("BF16 Compressor sharding requires two Gloo ranks.")
    model.save_pretrained(model_path, max_shard_size="8KB")
    mp.spawn(
        _bf16_compressor_worker,
        args=(str(model_path), (tmp_path / "compressor-fsdp").as_uri(), checkpointed),
        nprocs=2,
    )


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


def test_bf16_chunked_loss_preserves_fp32_head(model, model_path, tmp_path, monkeypatch):
    import sys

    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    from torchturbo.engine import TorchTurboEngine
    from torchturbo.engine.config import EngineConfig, LossChunkConfig, MixedPrecisionPolicy

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("BF16 Engine validation requires real FSDP2 and Gloo.")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'bf16-loss'}", rank=0, world_size=1)
    try:
        model.save_pretrained(model_path, max_shard_size="8KB")
        results = []
        for chunked in (False, True):
            engine = TorchTurboEngine(EngineConfig(
                mixed_precision=MixedPrecisionPolicy.BF16,
                loss_chunk=LossChunkConfig(enabled=chunked, chunk_size=4),
            ))
            model = engine.prepare_model(str(model_path))
            head = model.get_lm_head()
            loss = engine.compute_loss(model, packed_batch())
            loss.backward()
            gradient = head.weight.grad
            if isinstance(gradient, DTensor):
                gradient = gradient.full_tensor()
            results.append((loss.detach(), gradient.detach()))
        (full_loss, full_grad), (chunked_loss, chunked_grad) = results
        torch.testing.assert_close(chunked_loss, full_loss, atol=2e-6, rtol=0)
        torch.testing.assert_close(chunked_grad, full_grad, atol=3e-6, rtol=3e-5)
        assert full_grad.dtype is torch.float32
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_router_correction_bias_changes_selection_only(config, monkeypatch, dtype):
    from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41MoE
    from torchturbo.models.deepseek_v41.parallel_plan import replace_moe

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    text = config.text_config
    text.num_experts_per_tok = 1
    text.gate_temp = 2.0
    native = DeepseekV41MoE(text, layer_idx=0, vision_enabled=False)
    router = replace_moe(native, config, {"ep_size": 1, "ep_group": None}).router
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
    logits = expected_logits.flatten(0, 1) / 2
    reference = torch.nn.functional.softplus(logits[:, 1]).sqrt() * text.routed_scaling_factor
    assert indices.tolist() == [[1], [1]]
    assert mask.tolist() == [[False, True], [False, True]]
    torch.testing.assert_close(probabilities[:, 1], reference, atol=2e-6, rtol=2e-5)
    actual_grads = torch.autograd.grad(probabilities.sum(), (x, router.weight))
    expected_grads = torch.autograd.grad(reference.sum(), (x, native.gate.weight))
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
