"""Compare one checkpointed packed SFT step with native and automatic dispatch."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM

from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig, OpsConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config
from torchturbo.models.deepseek_v41.npu import _mhc_post, _mhc_pre
from torchturbo.ops import OpPolicy
from torchturbo.runtime import TurboDevice, get_device_runtime


def _train_policy(rank, source, policy, result):
    def snapshot(value):
        if isinstance(value, DTensor):
            value = value.to_local()
        return value.detach().cpu().clone()

    runtime = get_device_runtime()
    torch.manual_seed(1806)
    dist.init_process_group(
        runtime.dist_backend, init_method=result.with_suffix(".pg").as_uri(),
        rank=rank, world_size=1, timeout=timedelta(seconds=120),
    )
    try:
        # This reduced model exercises fused mHC with smaller attention heads.
        overrides = {
            "sparse_flash_mla": "torch_sparse_flash_mla",
            "lightning_indexer_v2": "torch_lightning_indexer_v2",
            "csa2_compressor": "torch_csa2_compressor",
        }
        engine = TorchTurboEngine(EngineConfig(
            ops=OpsConfig(policy=policy, overrides=overrides),
            activation_checkpointing=ActivationCheckpointingConfig(enabled=True),
        ))
        model = engine.prepare_model(str(source))
        model.train()
        assert all(layer._hc_pre.__func__ is _mhc_pre for layer in model.layers)
        assert all(layer.hc_post.forward.__func__ is _mhc_post for layer in model.layers)
        provider = "npu" if policy is OpPolicy.AUTO else "torch"
        for name in ("mhc_pre_sinkhorn_premix", "mhc_post"):
            assert engine.ops.get_impl(name).op_spec().impl_name == f"{provider}_{name}"
        optimizer = engine.prepare_optimizer(torch.optim.SGD, lr=0.01, weight_decay=0.0)
        weights = dict(model.named_parameters())
        names = (
            "head.weight", "layers.0.hc_ffn_fn", "layers.1.attn.compressor.wkv.weight",
            "layers.1.ffn.experts.fc1_linear.weight",
        )
        before = {name: snapshot(weights[name]) for name in names}
        ids = torch.tensor([[4, 5, 6, 7, 8, 12, 13, 14]], device=runtime.device)
        cu = torch.tensor([0, 5, 8], dtype=torch.int32, device=runtime.device)
        batch = {
            "input_ids": ids, "labels": ids.clone(), "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
            "max_length_q": 5, "max_length_k": 5,
        }
        loss, output = engine.compute_loss(model, batch, return_outputs=True)
        loss.backward()
        grads = {name: snapshot(weights[name].grad) for name in names}
        optimizer.step()
        updates = {name: snapshot(weights[name]) - before[name] for name in names}
        torch.save((snapshot(output.logits), snapshot(loss), grads, updates), result)
    finally:
        dist.destroy_process_group()


def _policy_result(source, policy):
    result = source.parent / f"{policy.value}.pt"
    # The process-wide dispatcher is configured once, at Engine initialization.
    mp.spawn(_train_policy, args=(source, policy, result), nprocs=1)
    return torch.load(result, map_location="cpu", weights_only=True)


def test_fused_model_matches_native_training(tmp_path):
    if get_device_runtime().turbo_device is not TurboDevice.NPU:
        pytest.skip("This test requires the NPU runtime.")
    config = DeepseekV41Config(text_config={
        "vocab_size": 32, "hidden_size": 128, "num_hidden_layers": 3,
        "moe_intermediate_size": 128, "num_attention_heads": 2, "head_dim": 64,
        "qk_rope_head_dim": 32, "q_lora_rank": 128, "o_lora_rank": 32, "o_groups": 1,
        "rms_norm_eps": 1e-6, "n_routed_experts": 2, "num_experts_per_tok": 2,
        "compress_ratios": [0, 2, 2], "kv_source_layer_ids": [1],
        "index_source_layer_ids": [1], "index_n_heads": 2, "index_head_dim": 32,
        "max_position_embeddings": 128,
    })
    torch.manual_seed(1806)
    reference = AutoModelForCausalLM.from_config(config)
    source = tmp_path / "source"
    reference.save_pretrained(source, max_shard_size="512KB")

    logits, loss, grads, updates = _policy_result(source, OpPolicy.NATIVE)
    fused_logits, fused_loss, fused_grads, fused_updates = _policy_result(source, OpPolicy.AUTO)
    assert all(torch.count_nonzero(tensor) for tensor in (*grads.values(), *updates.values()))
    torch.testing.assert_close(fused_logits, logits, rtol=5e-2, atol=1e-2)
    torch.testing.assert_close(fused_loss, loss, rtol=2e-2, atol=1e-2)
    torch.testing.assert_close(fused_grads, grads, rtol=1e-1, atol=5e-3)
    torch.testing.assert_close(fused_updates, updates, rtol=1e-1, atol=5e-5)
