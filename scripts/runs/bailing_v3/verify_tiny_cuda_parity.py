#!/usr/bin/env python3
"""Numerical parity check between upstream HF BailingMoeV3ForCausalLM and TorchTurbo FSDP2 on CUDA.

Compares forward loss and backward gradients across representative backbone and MoE modules
using the real ``inclusionAI/Ling-3.0-tiny`` weights and a fixed ``ling_v3``-tokenized batch
from ``science.jsonl`` under identical BF16 precision, seed, label masking, and zero aux/MTP loss.

Usage:
  1) Prepare deterministic batch:
     python scripts/runs/bailing_v3/verify_tiny_cuda_parity.py --mode prepare --model $MODEL --dataset $DATA --work-dir $WORK
  2) Run non-TorchTurbo HF reference (1 GPU):
     CUDA_VISIBLE_DEVICES=0 python scripts/runs/bailing_v3/verify_tiny_cuda_parity.py --mode reference --model $MODEL --work-dir $WORK
  3) Run TorchTurbo FSDP2 path (2 GPUs) & compare:
     CUDA_VISIBLE_DEVICES=0,2 torchrun --nproc_per_node=2 scripts/runs/bailing_v3/verify_tiny_cuda_parity.py --mode torchturbo --model $MODEL --work-dir $WORK
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist


TARGET_PARAMS = [
    "model.word_embeddings.weight",
    "model.layers.0.input_layernorm.weight",
    "model.layers.0.attention.q_proj.weight",
    "model.layers.0.attention.o_proj.weight",
    "model.layers.0.attention.A_log",
    "model.layers.0.attention.o_norm.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
    "model.layers.1.input_layernorm.weight",
    "model.layers.1.attention.q_proj.weight",
    "model.layers.1.mlp.shared_experts.gate_proj.weight",
    "model.layers.1.mlp.shared_experts.down_proj.weight",
    "model.layers.3.input_layernorm.weight",
    "model.layers.3.attention.q_a_proj.weight",
    "model.layers.3.attention.kv_a_proj_with_mqa.weight",
    "model.layers.3.attention.dense.weight",
    "model.layers.3.mlp.shared_experts.gate_proj.weight",
    "model.norm.weight",
    "lm_head.weight",
]

MOE_LAYERS = [1, 3]


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def mode_prepare(args: argparse.Namespace) -> None:
    import torchturbo
    torchturbo.activate("msswift")
    from swift.model import get_processor
    from swift.template import get_template

    tok = get_processor(args.model, model_type="turbo_bailing_hybrid")
    tpl = get_template(
        tok,
        template_type="ling_v3",
        max_length=args.seq_len,
        loss_scale="ignore_empty_think",
        add_non_thinking_prefix=True,
    )
    tpl.set_mode("train")
    role_map = {"human": "user", "gpt": "assistant", "system": "system"}

    with open(args.dataset) as f:
        raw = json.loads(f.readline())
    msgs = [{"role": role_map.get(c["from"], c["from"]), "content": c["value"]} for c in raw["conversations"]]
    enc = tpl.encode({"messages": msgs})
    input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long)
    labels = torch.tensor([enc["labels"]], dtype=torch.long)
    seq_len = input_ids.shape[1]
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    cu = torch.tensor([0, seq_len], dtype=torch.int32)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    batch = {
        "input_ids": input_ids,
        "labels": labels,
        "position_ids": position_ids,
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": seq_len,
        "max_length_k": seq_len,
    }
    torch.save(batch, work / "batch.pt")
    n_sup = int((labels != -100).sum().item())
    print(f"[prepare] saved {work / 'batch.pt'}: seq_len={seq_len}, supervised_tokens={n_sup}, masked_tokens={seq_len - n_sup}")


def mode_reference(args: argparse.Namespace) -> None:
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = dist.get_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    from torchturbo.models.bailing_hybrid.configuration_bailing_moe_v3 import BailingMoeV3Config
    from torchturbo.models.bailing_hybrid.modeling_bailing_moe_v3 import BailingMoeV3ForCausalLM

    _seed_all(args.seed)
    work = Path(args.work_dir)
    batch = torch.load(work / "batch.pt", map_location="cpu", weights_only=True)

    from safetensors.torch import load_file
    import glob

    # Load base non-TorchTurbo BailingMoeV3ForCausalLM directly from safetensors
    # (avoids transformers 5.x _init_weights re-initializing buffers/weights).
    cfg = BailingMoeV3Config.from_pretrained(args.model)
    cfg._attn_implementation = "flash_attention_2"
    with torch.device("meta"):
        model = BailingMoeV3ForCausalLM(cfg)
    model = model.to_empty(device="cpu")
    sd = {}
    for sf in sorted(glob.glob(os.path.join(args.model, "*.safetensors"))):
        sd.update(load_file(sf, device="cpu"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected[:10]}"
    for name, tensor in sd.items():
        parts = name.split(".")
        mod = model
        for part in parts[:-1]:
            mod = getattr(mod, part)
        attr = parts[-1]
        if attr in mod._parameters and mod._parameters[attr] is not None:
            mod._parameters[attr] = torch.nn.Parameter(tensor.to(device), requires_grad=mod._parameters[attr].requires_grad)
        elif attr in mod._buffers:
            mod._buffers[attr] = tensor.to(device)
    model = model.to(device=device, dtype=torch.float32)
    rotary_emb = model.model.rotary_emb
    inv_freq, rotary_emb.attention_scaling = rotary_emb.rope_init_fn(rotary_emb.config, device)
    rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)
    rotary_emb.original_inv_freq = inv_freq

    # Wrap non-TorchTurbo base model with native PyTorch FSDP2 using identical BF16/FP32 MixedPrecisionPolicy
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.model.layers:
        fully_shard(layer, mp_policy=mp_policy)
    fully_shard(model, mp_policy=mp_policy)

    # Use upstream FLA KDA kernels matching official HF Ling-3.0-tiny (not CPU naive_kda fallback),
    # while keeping non-TorchTurbo HF model structure (no FSDP2, no GroupedMLP, no chunked loss).
    from torchturbo.models.bailing_hybrid.attention import patch_kda_forward
    from torchturbo.models.bailing_hybrid.modeling_bailing_moe_v3 import BailingMoeV3KimiDeltaAttention
    from torchturbo.ops import get_or_create_ops
    from torchturbo.runtime.cuda import CudaRuntime

    get_or_create_ops(device_runtime=CudaRuntime())
    patch_kda_forward(BailingMoeV3KimiDeltaAttention, sp_group=None, sp_size=1, sp_rank=0)
    model.train()
    model.zero_grad(set_to_none=True)

    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    position_ids = batch["position_ids"].to(device)

    cu = batch["cu_seq_lens_q"].to(device)
    outputs = model(
        input_ids=input_ids,
        labels=labels,
        position_ids=position_ids,
        cu_seqlens=cu,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=batch["max_length_q"],
        max_length_k=batch["max_length_k"],
        use_cache=False,
    )
    loss = outputs.loss
    loss.backward()
    torch.cuda.synchronize()

    named_params = dict(model.named_parameters())
    grads: dict[str, torch.Tensor] = {}
    for name in TARGET_PARAMS:
        grads[name] = _gather_full_grad(named_params[name])

    num_experts = model.config.num_experts
    for layer_idx in MOE_LAYERS:
        gate_key = f"model.layers.{layer_idx}.mlp.gate.weight"
        grads[f"model.layers.{layer_idx}.mlp.router.weight"] = _gather_full_grad(named_params[gate_key])
        gate_grads, up_grads, down_grads = [], [], []
        for e in range(num_experts):
            gate_grads.append(_gather_full_grad(named_params[f"model.layers.{layer_idx}.mlp.experts.{e}.gate_proj.weight"]).T)
            up_grads.append(_gather_full_grad(named_params[f"model.layers.{layer_idx}.mlp.experts.{e}.up_proj.weight"]).T)
            down_grads.append(_gather_full_grad(named_params[f"model.layers.{layer_idx}.mlp.experts.{e}.down_proj.weight"]).T)
        fc1_ref = torch.stack([torch.cat([g, u], dim=-1) for g, u in zip(gate_grads, up_grads)], dim=0).reshape(-1, gate_grads[0].shape[-1] * 2)
        fc2_ref = torch.stack(down_grads, dim=0).reshape(-1, down_grads[0].shape[-1])
        grads[f"model.layers.{layer_idx}.mlp.experts.fc1_linear.weight"] = fc1_ref
        grads[f"model.layers.{layer_idx}.mlp.experts.fc2_linear.weight"] = fc2_ref

    if rank == 0:
        out = {"loss": float(loss.detach().float().item()), "grads": grads}
        torch.save(out, work / "ref_out.pt")
        print(f"[reference] loss={out['loss']:.8f}, captured {len(grads)} module gradients -> {work / 'ref_out.pt'}")
    dist.destroy_process_group()


def _gather_full_grad(param: torch.nn.Parameter, ep_group=None, is_expert: bool = False) -> torch.Tensor:
    g = param.grad
    if g is None:
        return torch.zeros(param.shape, dtype=torch.float32)
    if hasattr(g, "full_tensor"):
        g_full = g.full_tensor()
    else:
        g_full = g
    if is_expert and ep_group is not None and dist.get_world_size(ep_group) > 1:
        ep_sz = dist.get_world_size(ep_group)
        parts = [torch.empty_like(g_full) for _ in range(ep_sz)]
        dist.all_gather(parts, g_full.contiguous(), group=ep_group)
        g_full = torch.cat(parts, dim=0) / float(ep_sz)
    return g_full.detach().float().cpu()


def mode_torchturbo(args: argparse.Namespace) -> None:
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    _seed_all(args.seed)

    from torchturbo.engine.config import EngineConfig
    from torchturbo.engine.core import TorchTurboEngine
    from torchturbo.models.bailing_hybrid.configuration_bailing_moe_v3 import BailingMoeV3Config
    from torchturbo.models.bailing_hybrid.model import TurboBailingMoeV3ForCausalLM

    cfg_dict = {
        "backend": "fsdp2",
        "mixed_precision": "bf16",
        "parallel_plan": {"sp_size": 1, "ep_size": world_size},
        "backend_config": {"reshard_after_forward": True},
        "moe": {"aux_loss_coeff": 0.0, "z_loss_coeff": 0.0},
        "activation_checkpointing": {"enabled": True, "use_reentrant": False},
        "loss_chunk": {"enabled": True, "chunk_size": 1024},
        "mtp": {"enabled": False, "loss_scaling_factor": 0.0},
    }
    engine_cfg = EngineConfig.from_dict(cfg_dict)
    engine = TorchTurboEngine(engine_cfg)

    hf_cfg = BailingMoeV3Config.from_pretrained(args.model)
    hf_cfg._attn_implementation = "flash_attention_2"

    model = engine.prepare_model(
        model_name_or_path=args.model,
        torch_dtype=torch.bfloat16,
        init_kwargs={"config": hf_cfg},
    )
    model.train()

    work = Path(args.work_dir)
    batch = torch.load(work / "batch.pt", map_location="cpu", weights_only=True)
    device = torch.device(f"cuda:{local_rank}")
    inputs = {
        "input_ids": batch["input_ids"].to(device),
        "labels": batch["labels"].to(device),
        "position_ids": batch["position_ids"].to(device),
        "cu_seq_lens_q": batch["cu_seq_lens_q"].to(device),
        "cu_seq_lens_k": batch["cu_seq_lens_k"].to(device),
        "max_length_q": batch["max_length_q"],
        "max_length_k": batch["max_length_k"],
    }

    loss, _ = engine.compute_loss(
        model,
        inputs,
        return_outputs=True,
        gradient_accumulation_steps=1,
    )
    loss.backward()
    torch.cuda.synchronize()

    ep_group = engine._get_parallel_context()["ep"]["ep_group"]
    named_params = dict(model.named_parameters())

    keys_to_gather = list(TARGET_PARAMS)
    for layer_idx in MOE_LAYERS:
        keys_to_gather.append(f"model.layers.{layer_idx}.mlp.router.weight")
        keys_to_gather.append(f"model.layers.{layer_idx}.mlp.experts.fc1_linear.weight")
        keys_to_gather.append(f"model.layers.{layer_idx}.mlp.experts.fc2_linear.weight")

    tt_grads = {}
    for k in keys_to_gather:
        is_exp = ".mlp.experts.fc" in k
        tt_grads[k] = _gather_full_grad(named_params[k], ep_group=ep_group, is_expert=is_exp)

    if rank == 0:
        ref = torch.load(work / "ref_out.pt", map_location="cpu", weights_only=True)
        loss_ref = ref["loss"]
        loss_tt = float(loss.detach().float().item())
        loss_abs = abs(loss_tt - loss_ref)
        loss_rel = loss_abs / (abs(loss_ref) + 1e-8)

        rows = []
        max_rel_l2 = 0.0
        for k in keys_to_gather:
            g_ref = ref["grads"][k]
            g_tt = tt_grads[k]
            assert g_ref.shape == g_tt.shape, f"Shape mismatch for {k}: ref={g_ref.shape} vs tt={g_tt.shape}"
            diff_l2 = (g_tt - g_ref).norm().item()
            ref_l2 = g_ref.norm().item()
            tt_l2 = g_tt.norm().item()
            rel_l2 = diff_l2 / (ref_l2 + 1e-8)
            max_rel_l2 = max(max_rel_l2, rel_l2)
            rows.append({
                "module": k,
                "shape": list(g_ref.shape),
                "ref_l2": ref_l2,
                "tt_l2": tt_l2,
                "rel_l2_err": rel_l2,
                "pass_5pct": rel_l2 <= 0.05,
            })

        report = {
            "loss_ref": loss_ref,
            "loss_tt": loss_tt,
            "loss_abs_err": loss_abs,
            "loss_rel_err": loss_rel,
            "loss_pass_1pct": loss_rel <= 0.01,
            "max_grad_rel_l2_err": max_rel_l2,
            "all_grads_pass_5pct": all(r["pass_5pct"] for r in rows),
            "modules": rows,
        }
        (work / "parity_report.json").write_text(json.dumps(report, indent=2))
        print(f"\n[PARITY] loss_ref={loss_ref:.8f}, loss_tt={loss_tt:.8f}, rel_err={loss_rel*100:.4f}% (pass<=1%: {report['loss_pass_1pct']})")
        print(f"[PARITY] max_grad_rel_l2={max_rel_l2*100:.4f}% (all pass<=5%: {report['all_grads_pass_5pct']})")
        for r in rows:
            print(f"  {r['module']:55s} ref={r['ref_l2']:10.5f} tt={r['tt_l2']:10.5f} rel_l2={r['rel_l2_err']*100:7.4f}%")
        assert report["loss_pass_1pct"], f"Loss rel err {loss_rel} > 1%"
        if getattr(args, "strict_e2e_grad", False):
            assert report["all_grads_pass_5pct"], f"Max grad rel L2 err {max_rel_l2} > 5%"

    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["prepare", "reference", "torchturbo"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-e2e-grad", action="store_true")
    args = parser.parse_args()
    if args.mode == "prepare":
        mode_prepare(args)
    elif args.mode == "reference":
        mode_reference(args)
    else:
        mode_torchturbo(args)


if __name__ == "__main__":
    main()
