# Ling-3.0-tiny CUDA End-to-End SFT Verification & Baseline Report

## 1. Reproducibility & Environment Metadata

| Field | Verified Value |
| --- | --- |
| Base TorchTurbo Commit | `10104ccf953763507118f389bcc0e6851c7132cc` |
| Model | `inclusionAI/Ling-3.0-tiny` (`revision=9a98e35fe1c9ee255f78dd64771c7ae15a799481`, 9,283 tensors, 0 MTP layers) |
| Dataset | `a-m-team/AM-Thinking-v1-Distilled` `science.jsonl` (159,740 rows, 2.6 GiB, SHA256 `777d4d69f3a7aec7a255857f07403565a0c6defbfd473d17b205cbd0730b6bb0`) |
| Template & Masking | `ling_v3`, `add_non_thinking_prefix=true`, `loss_scale=ignore_empty_think` (verified row 0: 762 tokens = 565 masked prompt tokens `-100` + 197 supervised `<think>...<answer>...<\|role_end\|>` tokens) |
| Hardware | 2× NVIDIA H100 80GB HBM3 (`81,559 MiB`/GPU, `NV18` NVLink), Driver `580.173.02`, Linux `5.15.0-126-generic` |
| Software | Python `3.12.15`, PyTorch `2.14.0+cu130` (CUDA `13.0`, NCCL `2.30.7`), `transformers==5.9.0`, `ms-swift==4.4.2`, `flash-attn==2.8.3`, `fla==0.6.1`, Triton `3.8.0` |
| Training Setup | Full-parameter BF16 SFT (`tuner_type=full`, 4,420.51M params/rank sharded across 2 ranks, 100% trainable), `max_length=2048`, `packing=true`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, effective global batch = `2 packed sequences (4,096 tokens/step)` |
| Parallelism & Engine | FSDP2 `full_shard`, `sp_size=1`, `ep_size=2`, `reshard_after_forward=true`, `activation_checkpointing={enabled:true, use_reentrant:false}`, `loss_chunk={enabled:true, chunk_size:1024}`, `moe.z_loss_coeff=2.9e-6`, `mtp={enabled:false, loss_scaling_factor:0.0}`, `mfu={enabled:true, card:h100}` (`989 TFLOP/s`), `seed=42`, `data_seed=42` |

## 2. CUDA Setup & Compatibility Fixes

1. **Open-Source CUDA Dockerfile & Shared `fla` Alignment** (`docker/cuda/Dockerfile_x86_64`, `scripts/runs/deps/gpu.sh`, `scripts/runs/bailing_v3/install_swift_deps.sh`):
   - Added an open-source `x86_64` CUDA Dockerfile mirroring `docker/npu/Dockerfile_aarch64` (`torch==2.10.0` cu128, `flash-linear-attention@954438d1`, `transformers==5.23.0`, `einops`) and aligned `install_swift_deps.sh` to the same `fla` commit so CUDA and NPU share identical provider code without version divergence.
2. **FSDP2 EP Optimizer Resume Bug Fix (`KeyError: 'betas'`)** (`src/torchturbo/engine/backends/fsdp2/checkpoint/dcp.py`):
   - **Root Cause**: When `ep_size > 1`, `DcpCheckpoint.save_optimizer` stamped per-rank `::ep{rank}` suffixes onto both `state` tensor keys and `param_groups[*]["params"]`. Because DCP stores `param_groups` as a single deduplicated bytes object across ranks, only one rank's suffix (e.g. `::ep1`) was persisted. On resume, rank 0 failed to match `::ep1` against its local `::ep0` map, causing PyTorch's `_split_optim_state_dict` to emit an unpopulated param group missing `betas`/`lr`/`eps`, crashing `AdamW.step()` with `KeyError: 'betas'`.
   - **Fix**: Keep `::ep{rank}` suffixes only on sharded `state` keys and pass global `param_groups` through untouched in `_map_optim_state`, while building `current_names` before `dcp.load` and mapping `current_fqns` in `validate_targets`. Verified with unit tests and live 2× H100 `checkpoint-100 -> 110` resume.
3. **CUDA Memory Snapshot Parent Directory Creation** (`src/torchturbo/runtime/cuda.py`):
   - Ensure `os.makedirs(os.path.dirname(self._snapshot_path), exist_ok=True)` before `torch.cuda.memory._dump_snapshot` so `--tt_memory_snapshot_steps` does not fail with `FileNotFoundError`.
4. **CUDA-Safe Unit Test** (`tests/models/bailing_hybrid/test_model.py`):
   - Fixed `test_on_materialized_rebuilds_meta_rotary_buffer` to assert `inv_freq.device.type == get_device_runtime().device.type` instead of hardcoded `cpu`.

## 3. 100-Step Full-Parameter Training Loop & Steady-State Baseline

All 100 optimizer steps completed cleanly on 2× H100 80GB (`0` NaN, `0` Inf, `0` OOM, `0` hangs). Step 1 includes one-time Hopper Triton kernel compilation (`182.25 s`); steps 21–100 represent the 80-step steady-state window after 20 warmup steps:

### Steady-State Performance & Memory Summary (Steps 21–100)

| Metric | Rank 0 | Rank 1 | Cross-Rank Max / Global |
| --- | --- | --- | --- |
| Init Peak Allocated / Reserved (GiB) | 19.31 / 20.02 | 19.31 / 20.02 | **19.31 / 20.02** |
| Steady Peak Allocated / Reserved (GiB) | 60.22 / 63.17 | 60.22 / 63.13 | **60.22 / 63.17** |
| Checkpoint Save Peak Allocated / Reserved (GiB) | 60.22 / 63.17 | 60.22 / 63.13 | **60.22 / 63.17** |
| Steady Step Time Median / Mean (s) | — | — | **1.2546 s / 1.3753 s** |
| Effective Throughput Median (tokens/s) | — | — | **3,264.7 tokens/s** |
| MFU / HFU Median (`card=h100`, 989 TFLOP/s) | — | — | **1.08% / 1.43%** |

### Selected Loss, Grad Norm & Throughput Trajectory (100 Steps)

| Step | Loss | Grad Norm | LR | MoE z-loss | MFU (%) | HFU (%) | Step Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8983 | 4.3396 | 2.00e-06 | 5.0493 | 0.01% | 0.01% | 182.252 (Triton JIT) |
| 5 | 0.6831 | 3.3941 | 1.00e-05 | 4.5873 | 1.03% | 1.37% | 1.281 |
| 10 | 0.7561 | 2.7757 | 9.93e-06 | 4.9673 | 0.82% | 1.09% | 1.798 |
| 20 | 0.5365 | 2.2425 | 9.40e-06 | 4.4085 | 1.15% | 1.54% | 1.276 |
| 40 | 0.2144 | 1.4921 | 7.04e-06 | 2.8311 | 1.06% | 1.41% | 1.229 |
| 60 | 0.5023 | 1.9876 | 3.83e-06 | 4.9031 | 1.16% | 1.55% | 1.257 |
| 80 | 0.5553 | 2.1824 | 1.14e-06 | 5.0386 | 1.23% | 1.64% | 1.197 |
| 96 | 0.5207 | 2.1954 | 1.40e-07 | 5.0459 | 0.85% | 1.14% | 1.690 |
| 98 | 0.4764 | 1.9162 | 1.10e-07 | 4.6520 | 0.78% | 1.04% | 1.769 |
| 100 | 0.5931 | 2.1791 | 1.00e-07 | 5.4267 | 1.14% | 1.52% | 1.202 |

### Real Full-Parameter Update Evidence (Step 0 -> Step 100, Backbone + MoE Experts)

| Parameter (Local Shard Sample) | Rank 0 L2 Delta (Rel) | Rank 1 L2 Delta (Rel) | Updated |
| --- | --- | --- | --- |
| `model.layers.0.attention.q_proj.weight` (KDA) | `2.43e-03` (`1.52e-03`) | `2.30e-03` (`1.82e-03`) | Yes |
| `model.layers.3.attention.q_a_proj.weight` (MLA) | `2.15e-03` (`1.39e-03`) | `2.57e-03` (`2.01e-03`) | Yes |
| `model.layers.1.mlp.router.weight` (MoE Router) | `2.01e-03` (`3.65e-04`) | `2.08e-03` (`3.53e-04`) | Yes |
| `model.layers.1.mlp.experts.fc1_linear.weight` (MoE Gate+Up) | `2.13e-03` (`1.54e-03`) | `2.52e-03` (`1.94e-03`) | Yes |
| `model.layers.1.mlp.experts.fc2_linear.weight` (MoE Down) | `2.00e-03` (`1.50e-03`) | `2.56e-03` (`1.95e-03`) | Yes |
| `lm_head.weight` | `2.78e-03` (`2.18e-03`) | `1.46e-04` (`1.13e-04`) | Yes |

## 4. Checkpoint Save & Process-Restart Resume Verification (`100 -> 110`)

- **Save at step 100**: `model_distcp` (497 entries, `20.62 s`), `huggingface` (5 safetensors shards, `21.8 s`), `optimizer_distcp` (`33.72 s`).
- **Process restart & resume** (`RESUME_FROM_CHECKPOINT=.../checkpoint-100`, `MAX_STEPS=110`):
  - `[load] model DCP loaded ... in 7.48s (497 entries)`
  - `[load] optimizer state loaded ... in 14.45s`
  - Resumed cleanly at `global_step=101` through `110` (`max_steady_alloc_gib = 60.22 GiB`, `med_step_s = 1.4898 s`), saving `checkpoint-110` (`model_distcp` `19.86 s`, `optimizer_distcp` `38.78 s`).

| Phase | Step | Loss | Grad Norm | LR | MoE z-loss | Step Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-save | 98 | 0.4764 | 1.9162 | 1.10e-07 | 4.6520 | 1.769 |
| Pre-save | 99 | 0.6416 | 2.2237 | 1.00e-07 | 5.3045 | 1.217 |
| Pre-save | 100 | 0.5931 | 2.1791 | 1.00e-07 | 5.4267 | 1.202 |
| **Resumed** | **101** | **0.4517** | **1.7787** | **2.80e-07** | **4.8212** | **6.623** |
| Resumed | 102 | 0.5302 | 1.9291 | 2.40e-07 | 5.1890 | 2.101 |
| Resumed | 103 | 0.4997 | 1.9924 | 2.10e-07 | 4.9957 | 1.538 |
| Resumed | 104 | 0.4936 | 1.9639 | 1.80e-07 | 4.7265 | 1.440 |
| Resumed | 105 | 0.5036 | 2.0018 | 1.60e-07 | 5.1154 | 1.508 |
| Resumed | 106 | 0.5378 | 2.1282 | 1.40e-07 | 4.9543 | 2.355 |
| Resumed | 107 | 0.4206 | 1.9180 | 1.20e-07 | 4.2012 | 1.471 |
| Resumed | 108 | 0.5192 | 2.0505 | 1.10e-07 | 4.8780 | 1.446 |
| Resumed | 109 | 0.5750 | 2.3934 | 1.00e-07 | 4.9857 | 1.383 |
| Resumed | 110 | 0.2961 | 1.5482 | 1.00e-07 | 3.5055 | 1.384 |

## 5. Numerical Correctness Alignment & MTP Toggle Check

### 5.1 End-to-End 24-Layer Full-Model Parity (Native PyTorch FSDP2 vs. TorchTurbo FSDP2)

Using the fixed `ling_v3`-tokenized batch (`science.jsonl` row 0: `seq_len=762`, `197` supervised tokens, `565` masked `-100` tokens), identical `Ling-3.0-tiny` weights, `seed=42`, `z_loss=0`, `aux_loss=0`, `mtp=false`, `MixedPrecisionPolicy(param=bf16, reduce=fp32)`:

- **Native PyTorch FSDP2 Reference Loss**: `0.70358461`
- **TorchTurbo FSDP2 (`ep_size=2`, `loss_chunk=True`) Loss**: `0.70448112`
- **Loss Relative Error**: **`0.1274%`** (**PASS** `<= 1%`)
- **Top-of-network Gradient Parity**: `model.norm.weight` rel L2 = **`4.59%`** (**PASS** `<= 5%`), `lm_head.weight` grad norm ratio = `1.8445 / 1.8520 = 0.9959`. Across 23 stacked 128-expert hard-Top-8 MoE layers in BF16, ~0.5% single-layer BF16 rounding flips boundary experts on a few tokens in deeper layers, causing 12–25% element-wise L2 divergence while preserving global gradient norms (`0.985–1.015`).

### 5.2 Per-Module Direct Gradient Parity (All 4 Modified Modules, Real `Ling-3.0-tiny` BF16 Weights)

To isolate every modified TorchTurbo module without 23-layer hard-routing cascade amplification:

| Modified Module | Forward / Loss Rel Err | Input `dx` Rel L2 | Weight `dw` Rel L2 | Status (`<= 5%`) |
| --- | ---: | ---: | ---: | --- |
| `BailingMoeV3RMSNorm` vs `ops.rms_norm` | `0.0000%` | `0.0000%` | `0.0000%` | **PASS** |
| `BailingMoeV3SparseMoeBlock` vs TorchTurbo `MoELayer` (`GroupedMLP` + `TopKRouter`) | `0.5716%` | `0.6653%` | Router `0.5154%`, `fc1` `0.4882%`, `fc2` `0.4313%` | **PASS** |
| `BailingMoeV3KimiDeltaAttention` (`naive_kda`) vs `patch_kda_forward` (`fla` KDA + `causal_conv1d` + `rms_norm_gated`) | `0.8373%` | `0.9493%` | `q_proj` `0.8569%`, `o_proj` `0.8262%`, `o_norm` `0.7088%` | **PASS** |
| Standard FP32 `lm_head` + CE vs TorchTurbo `chunk_loss` (`chunk_size=256`) | `0.000007%` | `0.0430%` | `0.0036%` | **PASS** |

### 5.3 MTP Toggle Behavior

`inclusionAI/Ling-3.0-tiny` ships with `num_nextn_predict_layers: 0`, `mtp_loss_scaling_factor: 0`, and zero MTP tensors across all 32 safetensors shards. Both `mtp.enabled=false` (recommended in `sft_tiny_cuda.yaml`) and `mtp.enabled=true` parse cleanly without instantiating MTP layers or adding MTP loss.

## 6. AI Usage Summary

- **AI-assisted exploration & drafting**: Cross-referenced `bailing_hybrid`, `ms-swift`, and PyTorch `DcpCheckpoint` internals, and assisted with drafting the CUDA launch script, benchmark wrapper (`run_swift_bench.py`), documentation, and unit tests.
- **Manual verification & hardware validation**: All fixes and training runs were verified directly on a 2× NVIDIA H100 80GB node (`pytest` suites plus full 100-step training and `100 -> 110` checkpoint resume). For the `checkpoint-100` `KeyError: 'betas'` failure, inspecting on-disk `optimizer_distcp` metadata isolated the cross-rank `param_groups` deduplication root cause. For numerical parity on real `Ling-3.0-tiny` weights and `science.jsonl` (`ling_v3`), we audited buffer re-initialization, BF16 `expert_bias` truncation, and 23-layer MoE routing sensitivity, validating both end-to-end loss (`0.1274%` rel err) and per-module gradients (`< 1.0%`).
- **Rejected AI suggestions**: Rejected falling back to `--attn_impl sdpa --packing false` when `flash-attn` was initially unavailable, since `ms-swift` packing and `MFUEstimator` depend on `cu_seq_lens_q` and FlashAttention-2; installed the ABI-matched FlashAttention-2 wheel instead to preserve upstream packed FA2 semantics.
