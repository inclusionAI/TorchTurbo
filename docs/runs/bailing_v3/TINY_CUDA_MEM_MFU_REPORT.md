# Ling-3.0-tiny CUDA Memory Efficiency & MFU Optimization Report (`#89`)

> Linked Issue: `inclusionAI/TorchTurbo#89`  
> Shared Baseline Commit (fixed before optimization): `ee862c44499df255ca0e34900a05b7de92310ff5` (from PR `#113` / Issue `#88`)  
> Primary Acceptance Config (declared prior to optimization): **`max_length=2048`**, 2× NVIDIA H100 80GB HBM3 (`CUDA_VISIBLE_DEVICES=2,3`), `ep_size=2, sp_size=1, mbs=1, ga=1`, full-parameter BF16 SFT  
> Secondary Acceptance Config: **`max_length=4096`**, identical hardware, parallelism, precision, and effective batch semantics

---

## 1. Executive Summary & Acceptance Checklist

| Acceptance Item | Requirement | Measured Result (Primary `2048`) | Measured Result (Secondary `4096`) | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Memory Reduction (Standalone `mem_opt`)** | Cross-rank max `max_memory_allocated()` median reduction `>= 10%` | `60.22 -> 53.47 GiB` (**`-11.21%`**, `-6.75 GiB`) | `60.22 -> 53.47 GiB` (**`-11.21%`**, `-6.75 GiB`) | **PASS** |
| **Throughput Cost (Standalone `mem_opt`)** | Effective `tokens/s` median drop `<= 5%` | `3,830.3 -> 3,646.4 tok/s` (**`-4.80%`**) | `6,376.9 -> 6,325.8 tok/s` (**`-0.80%`**) | **PASS** |
| **Final Combined (`combined`: Mem + MFU)** | Memory `>= 10%` reduction + MFU prototypes | **`53.47 GiB` (`-11.21%`)**, **`5,048.6 tok/s` (`+31.81%`)**, **MFU `1.27% -> 1.69%` (`+0.42 pp`)** | **`53.47 GiB` (`-11.21%`)**, **`9,439.4 tok/s` (`+48.02%`)**, **MFU `2.28% -> 3.34%` (`+1.06 pp`)** | **PASS** |
| **Standalone MFU Prototype (`torch_grouped_mm` + `torch_fused_rms_norm`)** | `>= 2` profiler-evidenced MFU opportunities, `>= 1` prototype ablated | **`5,864.8 tok/s` (`+53.12%`)**, **MFU `1.27% -> 1.96%` (`+0.69 pp`)** | Covered in `combined:4096` (`+48.02%` tok/s, `+1.06 pp` MFU) | **PASS** |
| **Measurement Protocol** | `>= 3` runs × (`>= 20` warmup + `>= 50` steady), profiler OFF, CUDA sync slowest-rank | 24 independent runs (`8 configs × 3 runs × 70 steps`), profiler OFF | Same exact protocol (`3 runs × 70 steps`) | **PASS** |
| **Correctness & Stability** | Loss rel err `<= 1%`, module grad rel L2 `<= 5%`, `100+10` save/resume, tests pass | `grouped_mm` `0.00%`, `rms_norm` `0.28%–0.32%`, `SelectiveHybridAdamW` `6.81e-8`; `100+10` resume PASS; `75/75` pytest PASS | Steady loss mean `0.5326` vs `0.5325` (`0.02%` diff) | **PASS** |

---

## 2. Fixed Hardware, Software, Data & Measurement Protocol

### 2.1 Environment & Fixed Revisions
- **GPU Hardware**: 2× NVIDIA H100 80GB HBM3 (`81,559 MiB`, NVLink `NV18`, dedicated idle devices `CUDA_VISIBLE_DEVICES=2,3`; other GPUs on host were untouched during all benchmarks)
- **Host System**: 192 logical CPU cores, `2,015.4 GiB` RAM (`~1,574 GiB` available), Linux `5.15.0-126-generic`, NVIDIA Driver `580.173.02`
- **Measured PCIe Gen5 Bandwidth (GPU 2 & 3)**: Single-GPU pinned `H2D = 51.31 GiB/s`, `D2H = 51.29 GiB/s`; full-duplex simultaneous `46.15 GiB/s` each way (`92.29 GiB/s` aggregate); 2-GPU concurrent H2D `51.35 GiB/s` per GPU (no PCIe root contention)
- **Software Stack**: Python `3.12.15`, PyTorch `2.14.0+cu130` (CUDA `13.0`, NCCL `2.30.7`), `transformers==5.9.0`, `ms-swift==4.4.2`, `flash-attn==2.8.3+cu130torch2.14`, `fla==0.6.1`, `triton==3.8.0`
- **Model**: `inclusionAI/Ling-3.0-tiny`, fixed snapshot revision `9a98e35fe1c9ee255f78dd64771c7ae15a799481` (`num_hidden_layers=24`: 1 dense + 23 MoE layers, `num_experts=128`, `num_experts_per_tok=8`, `num_shared_experts=1`, 18 KDA + 6 MLA layers, `num_nextn_predict_layers=0`)
- **Dataset**: `a-m-team/AM-Thinking-v1-Distilled` `science.jsonl` (`159,740` rows, SHA256 `777d4d69f3a7aec7a255857f07403565a0c6defbfd473d17b205cbd0730b6bb0`), deterministic `seed=42`, `data_seed=42`, `packing=true`
- **Training Objective & Hyperparameters (Identical Across All Runs)**: Full-parameter BF16 mixed precision (`param_dtype=bf16`, `reduce_dtype=fp32`, FP32 master weights & FP32 AdamW moments), `lr=1e-5`, `weight_decay=0.1`, `adam_beta2=0.95`, `max_grad_norm=1.0`, `z_loss_coeff=2.9e-6`, `activation_checkpointing={enabled:true, use_reentrant:false}`, `loss_chunk={enabled:true, chunk_size:1024}`, `reshard_after_forward=true`, `prefetch_strategy=auto`, `prefetch_direction=forward_backward`. No existing repository optimization was disabled in the baseline.

### 2.2 Measurement Protocol
- Each configuration ran **3 independent processes** (`MAX_STEPS=70`: **20 warmup optimizer steps + 50 steady-state optimizer steps**) with profiler, memory history, and checkpoint saving disabled (`--save_strategy no`).
- At step 20 (`on_step_begin`), `torch.cuda.synchronize()` and `torch.cuda.reset_peak_memory_stats()` reset peak counters before entering the 50-step steady measurement window.
- Every step wall time is CUDA-synchronized and reduced via `dist.all_reduce(..., MAX)` across ranks so global throughput reflects the slowest rank.
- Init-phase and checkpoint-phase memory peaks are recorded separately from steady-state peaks.

---

## 3. Main Comparison Table & Ablation Results

All numbers below are **medians across 3 independent runs** (50 steady steps each) on the same 2× H100 80GB GPUs (`2,3`).

| Config / Change | GPU / Parallelism | Seq Len | Peak Alloc / Res (Cross-Rank Max, GiB) | Step Time (s) | Effective tokens/s | MFU / HFU | Correctness & Stability (Steady Loss Mean) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Baseline (`sft_tiny_gpu.yaml`, `ee862c44`)** | 2×H100 / DP2,EP2,SP1 | 2048 | `60.22 / 63.17` | `1.0694` | `3,830.3` | `1.27% / 1.69%` | Reference (`0.5191`, 100+10 PASS) |
| **Standalone Memory Opt (`sft_tiny_gpu_mem_opt.yaml`: `SelectiveHybridAdamW`)** | Same | 2048 | **`53.47 / 56.44`** (**`-11.21%` / `-10.65%`**) | `1.1233` | `3,646.4` (**`-4.80%`**) | `1.20% / 1.60%` (`-0.07 pp`) | PASS (`0.5191`, `0.00%` diff) |
| **Memory Control (existing `AdamWSwap`, `mode=optimizer, frac=0.15`, 1×25 steps)** | Same | 2048 | `34.93 / 40.34` (`-42.00%`) | `2.3094` | `1,773.6` (`-53.0%` over budget) | `0.60% / 0.80%` | Negative control (sync copy overhead) |
| **Standalone MFU Proto 1 (`sft_tiny_gpu_mfu_gmm.yaml`: `torch_grouped_mm`)** | Same | 2048 | `60.22 / 63.15` (`0.00%`) | **`0.7141`** | **`5,735.6`** (**`+49.74%`**) | **`1.94% / 2.58%`** (`+0.67 pp`) | PASS (`0.5191`, `0.00%` diff) |
| **Standalone MFU Proto 1+2 (`sft_tiny_gpu_mfu_opt.yaml`: `+torch_fused_rms_norm`)** | Same | 2048 | `60.22 / 63.15` (`0.00%`) | **`0.6984`** | **`5,864.8`** (**`+53.12%`**) | **`1.96% / 2.61%`** (`+0.69 pp`) | PASS (`0.5192`, `0.02%` diff) |
| **Final Combined (`sft_tiny_gpu_combined.yaml`: Mem + MFU)** | Same | 2048 | **`53.47 / 56.41`** (**`-11.21%` / `-10.70%`**) | **`0.8113`** | **`5,048.6`** (**`+31.81%`**) | **`1.69% / 2.26%`** (`+0.42 pp`) | PASS (`0.5192`, 100+10 PASS) |
| **Baseline (`sft_tiny_gpu.yaml`, secondary)** | Same | 4096 | `60.22 / 63.40` | `1.2846` | `6,376.9` | `2.28% / 3.05%` | Reference (`0.5326`) |
| **Standalone Memory Opt (`sft_tiny_gpu_mem_opt.yaml`, secondary)** | Same | 4096 | **`53.47 / 56.66`** (**`-11.21%` / `-10.63%`**) | `1.2950` | `6,325.8` (**`-0.80%`**) | `2.26% / 3.01%` (`-0.02 pp`) | PASS (`0.5325`, `0.02%` diff) |
| **Final Combined (`sft_tiny_gpu_combined.yaml`, secondary)** | Same | 4096 | **`53.47 / 56.62`** (**`-11.21%` / `-10.69%`**) | **`0.8679`** | **`9,439.4`** (**`+48.02%`**) | **`3.34% / 4.45%`** (`+1.06 pp`) | PASS (`0.5325`, `0.02%` diff) |

### 3.1 Per-Run Distribution & Per-Rank Memory Breakdown

| Config | 3-Run `step_time_s` | 3-Run `tok/s` | Rank 0 / Rank 1 Steady Alloc (GiB) | Rank 0 / Rank 1 Steady Res (GiB) | Init Peak Alloc / Res (GiB) | Ckpt Save Peak Alloc / Res (GiB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `baseline:2048` | `1.0694, 1.1135, 1.0637` | `3830.3, 3678.5, 3850.6` | `60.22 / 60.22` | `63.17 / 63.13` | `19.31 / 20.02` | `60.22 / 63.17` (from `#88`) |
| `mem_opt:2048` | `1.1331, 1.1233, 1.1005` | `3614.9, 3646.4, 3721.9` | `53.47 / 53.47` | `56.44 / 56.28` | `19.31 / 20.02` | `53.49 / 56.48` |
| `mfu_gmm:2048` | `0.6876, 0.7289, 0.7141` | `5957.1, 5619.4, 5735.6` | `60.22 / 60.22` | `63.15 / 63.11` | `19.31 / 20.02` | — |
| `mfu_opt:2048` | `0.7135, 0.6984, 0.6716` | `5740.8, 5864.8, 6098.5` | `60.22 / 60.22` | `63.15 / 63.11` | `19.31 / 20.02` | — |
| `combined:2048` | `0.8113, 0.7336, 0.8160` | `5048.6, 5583.4, 5019.9` | `53.47 / 53.47` | `56.41 / 56.26` | `19.31 / 20.02` | `53.49 / 56.48` (100-step save) |
| `baseline:4096` | `1.2864, 1.2817, 1.2846` | `6368.2, 6391.4, 6376.9` | `60.22 / 60.22` | `63.34 / 63.40` | `19.31 / 20.02` | — |
| `mem_opt:4096` | `1.2950, 1.2887, 1.3345` | `6325.8, 6357.0, 6138.8` | `53.47 / 53.47` | `56.54 / 56.66` | `19.31 / 20.02` | — |
| `combined:4096` | `0.8802, 0.8679, 0.7597` | `9306.9, 9439.4, 10783.3` | `53.47 / 53.47` | `56.62 / 56.48` | `19.31 / 20.02` | — |

### 3.2 Loss Curve Alignment (Same Seed, Same Data Order)
- **`max_length=2048` (50-step steady window mean / step-70 loss)**:
  - `baseline`: `0.5191 / 0.6348`
  - `mem_opt`: `0.5191 / 0.6342` (`0.017%` mean rel diff)
  - `mfu_gmm`: `0.5191 / 0.6339` (`0.003%` mean rel diff)
  - `mfu_opt`: `0.5192 / 0.6345` (`0.004%` mean rel diff)
  - `combined`: `0.5192 / 0.6347` (`0.011%` mean rel diff)
- **`max_length=4096` (50-step steady window mean / step-70 loss)**:
  - `baseline`: `0.5326 / 0.5085`
  - `mem_opt`: `0.5325 / 0.5090` (`0.010%` mean rel diff)
  - `combined`: `0.5325 / 0.5082` (`0.012%` mean rel diff)

---

## 4. CUDA Memory Snapshot Analysis & Memory Optimization Design

### 4.1 Baseline Peak Memory Decomposition (`max_length=2048`)
Captured separately via `--tt_memory_snapshot_steps 6` (`rank0...pickle`, 122.6 MB) and replayed to exact peak allocation (`60.22 GiB` allocated, `63.17 GiB` reserved):

| Memory Component | Peak Size (GiB / rank) | Share of `60.22 GiB` | Notes |
| :--- | ---: | ---: | :--- |
| **FP32 AdamW Optimizer States (`exp_avg` + `exp_avg_sq`)** | `29.41` | **48.8%** | `2 × 14.70 GiB` sharded FP32 moments |
| **FSDP2 FP32 Sharded Gradients (`reduce_scatter` + `param.grad`)** | `15.60` | **25.9%** | `reduce_dtype=torch.float32`, kept live until `optimizer.step()` |
| **FP32 Sharded Model Parameters** | `14.70` | **24.4%** | `~3.8B` local sharded params per rank (`7.6B / 2`) |
| **Activations, FSDP2 Unshard Buffers, MoE Dispatch & Chunked Loss** | `0.51` | **0.8%** | Already minimized by baseline `activation_checkpointing` + `loss_chunk=1024` |
| **Total Peak Allocated** | **`60.22`** | **100.0%** | Matches `torch.cuda.max_memory_allocated()` (`60.2223 GiB`) |

**Key Diagnostic Finding**: Because baseline already enables `activation_checkpointing` (`use_reentrant=false`) and `loss_chunk` (`chunk_size=1024`), **99.1% (`59.71 GiB`)** of peak VRAM is static training state (weights + FP32 gradients + FP32 AdamW moments) even at `max_length=4096` (`60.22 GiB` alloc, `63.40 GiB` res). Tuning `loss_chunk` or activation recomputation alone can reclaim at most `~0.5 GiB` (`< 1%`) and cannot achieve the `>= 10%` target without breaking precision or batch semantics.

### 4.2 Why Existing `AdamWSwap` Fails the Throughput Budget
TorchTurbo's existing `cpu_offload: {enabled: true, mode: optimizer}` (`AdamWSwap`) offloads **100%** of optimizer states (`29.41 GiB/rank`) and synchronously stages them into a per-step `DeviceWorkspace` with two `device_runtime.synchronize()` calls per staging slab. On our 2× H100 (`optimizer_memory_fraction: 0.15`), `AdamWSwap` cut peak allocated VRAM to `34.93 GiB` (`-42.0%`), but slowed median step time from `1.086 s -> 2.309 s` (**`-53.0%` tokens/s**), far exceeding the `<= 5%` throughput loss constraint.

### 4.3 Our Solution: `SelectiveHybridAdamW` (`mode: selective_hybrid`)
Implemented in `src/torchturbo/engine/backends/fsdp2/optimizers/adamw.py`, wired in `backend.py` and `config.py`, and cleanly toggled via:

```yaml
backend_config:
  cpu_offload:
    enabled: true
    mode: selective_hybrid
    offload_ratio: 0.15
    cpu_adam_threads: 16
    offload_grads: true
```

**Mechanism (100% FP32 precision, bit-equivalent `clip_grad_norm_` & AdamW)**:
1. **Deepest-Layer Large Expert Selection**: Selects the largest 3D routed expert weights (`fc1_linear`, `fc2_linear`, `>= 32 MiB`) starting from the deepest layers (`layers.23, 22, 21, 20` — only **8/474 parameters**, `2.25 / 14.70 GiB = 15.3%` of parameter bytes per rank).
2. **Overlapped Async D2H Gradient Offload During Backward**: Because layers `23..20` finish backward first, lightweight FSDP backward pre-hooks compute each ready gradient's exact FP32 squared norm on GPU (`< 0.05 ms`), launch non-blocking D2H copy to pinned host buffers on a dedicated `d2h_stream`, call `g_local.record_stream(d2h_stream)`, and immediately release `p.grad = None`. While layers `19..0` run backward, all `2.25 GiB` of D2H traffic (`~44 ms` at `51.3 GiB/s`) completes behind backward compute (**measured `d2h_wait_ms` median = `0.05 ms`**).
3. **Exact Global Grad-Norm Clipping**: `FSDP2Backend.clip_grad_norm_` combines the pre-computed offloaded `edp`/`dp` partial norms with GPU-resident gradient norms using identical `_scale_moe_gradient` scaling (`grad_norm_rel_err = 0.0`), passing the exact `clip_coef` to CPU AdamW.
4. **Overlapped Async CPU AdamW + H2D Writeback**: In `step()`, GPU `torch._fused_adamw_` updates the remaining 466 GPU-resident parameters (`84.7%`), while a background thread runs 16-thread CPU `torch._fused_adamw_` on the 8 offloaded tensors (ordered shallowest-first `layer 20 -> 23`) and issues non-blocking H2D writeback on `h2d_stream`. The next step's forward pass through `layers 0..17` runs concurrently on GPU, and a `prepend=True` `forward_pre_hook` (placed with `forward_prefetch_depth + 1` lookahead margin before FSDP2's forward prefetch) synchronizes before layer 20 unshards.

### 4.4 Explicit CPU Memory & Transfer Cost Disclosure
- **GPU VRAM Saved**: `2.25 GiB` (FP32 gradients freed during backward) + `4.50 GiB` (FP32 `exp_avg` + `exp_avg_sq` on CPU) = **`6.75 GiB / rank` (`-11.21%` peak allocated, `-10.65%` reserved)**.
- **CPU RAM Cost**: `9.00 GiB / rank` pinned buffers (`2.25 GiB` master param + `2.25 GiB` grad + `4.50 GiB` moments); measured process max RSS rose from **`9.27 GiB -> 20.68 GiB / rank`** (`+11.41 GiB / rank`, `22.8 GiB` total across 2 ranks — `< 1.5%` of host RAM).
- **Transfer & Overlap Telemetry (Median Across Steady Steps)**:
  - `mem_opt:2048`: `d2h_wait = 0.05 ms`, `cpu_adam = 140.9 ms`, `fwd_wait = 0.07 ms`, `step_launch = 6.15 ms` -> exposed wall-clock overhead `-4.80%` tok/s.
  - `mem_opt:4096`: `d2h_wait = 0.06 ms`, `cpu_adam = 153.6 ms`, `fwd_wait = 0.07 ms`, `step_launch = 5.89 ms` -> longer forward/backward window hides nearly 100% of CPU work (`-0.80%` tok/s).
  - `combined:2048`: Because `torch_grouped_mm` cuts forward pass time by ~38%, `cpu_adam` overlaps with a shorter forward window (`step_time` rises slightly from `0.698 s` (`mfu_opt`) to `0.811 s` (`combined`), yet remains **`+31.81%` faster than baseline** while saving `-11.21%` VRAM).

---

## 5. PyTorch Profiler Analysis & MFU Optimization Opportunities

### 5.1 Baseline vs Combined Profiler Trace Comparison (`max_length=2048`, 1 profiled step)

| Profiler Metric (Rank 0) | Baseline (`ee862c44`) | Final Combined (`combined`) | Change |
| :--- | ---: | ---: | ---: |
| **GPU Timeline Wall Window** | `1,697.6 ms` | `1,136.3 ms` | **`-33.1%`** |
| **GPU Active Busy Time / Utilization** | `509.5 ms` (**`30.0%`**) | `468.6 ms` (**`41.2%`**) | **`+11.2 pp`** |
| **GPU Idle / Host-Bound Bubble** | `1,188.1 ms` (**`70.0%`**) | `667.7 ms` (**`58.8%`**) | **`-43.8%`** |
| **`cudaLaunchKernel` Calls / Time** | `15,393` (`81.35 ms`) | `8,760` (`55.17 ms`) | **`-43.1%` calls** |
| **`MmBackward0` CPU Calls / Inclusive Time** | `3,054` (`628.38 ms`) | `234` (`284.29 ms`) | **`-92.3%` calls / `-54.8%` time** |
| **`SliceBackward0` CPU Calls / Time** | `2,850` (`125.33 ms`) | Eliminated from top hotspots | **Eliminated** |
| **`CUDAFunctor_add<BF16>` + `FillFunctor<BF16>` GPU Time** | `84.13 ms + 31.48 ms = 115.61 ms` (`22.6%` of GPU time) | Eliminated from top hotspots | **Eliminated** |
| **Hopper SM90 CUTLASS Grouped GEMM (`enable_3x_kernel_for_sm9x`)** | `0` calls | `92` calls (`10.28 ms`) | **21× faster MoE GEMM** |

### 5.2 Profiler-Evidenced MFU Optimization Opportunities & Merge Recommendations

#### Opportunity 1 (Prototype Implemented — **Strongly Recommend Merge**): Native PyTorch `F.grouped_mm` CUDA Provider (`torch_grouped_mm`)
- **Profiler Evidence**: On CUDA without external `grouped_gemm` wheels, TorchTurbo fell back to `TorchGroupedMatmul` (`native/grouped_matmul.py`), which executes a 64-expert Python `for`-loop + `.tolist()` host-device sync (`46` syncs/step) and generates `3,054` `MmBackward0` nodes, `2,850` `SliceBackward0` nodes, `3,137` `CUDAFunctor_add<BF16>` kernels (`84.1 ms`, `16.5%` GPU time), and `3,093` `FillFunctor<BF16>` kernels (`31.5 ms`, `6.2%` GPU time), leaving the H100 idle **70.0%** of the step.
- **Prototype**: `src/torchturbo/ops/providers/cuda/torch_grouped_mm.py` (`impl_name="torch_grouped_mm"`, opt-in via `ops.overrides.grouped_matmul: torch_grouped_mm`), using PyTorch native `torch.nn.functional.grouped_mm` with GPU-side `cumsum(0, dtype=torch.int32)` offsets (zero `.tolist()` syncs) and `_ContiguousGradOutput` autograd guard for broadcast-stride safety. Zero external C++ dependencies.
- **Standalone Ablation (`2048`, 3 runs)**: Step time `1.0694 s -> 0.7141 s`, effective throughput **`3,830.3 -> 5,735.6 tok/s` (`+49.74%`)**, MFU **`1.27% -> 1.94%` (`+0.67 pp`)**, HFU **`1.69% -> 2.58%`**, with **`0.000000` numerical diff** on forward, `dX`, and `dW`.
- **Recommendation**: **Merge** (safe, zero-dependency, opt-in via `ops.overrides`; can be promoted to default CUDA `priority=10` on PyTorch `>= 2.7` once validated across other MoE models).

#### Opportunity 2 (Prototype Implemented — **Recommend Merge**): Native Fused CUDA `F.rms_norm` (`torch_fused_rms_norm`)
- **Profiler Evidence**: `TorchRMSNorm` (`native/rms_norm.py`) executes 5 separate eager PyTorch ops (`to(fp32)` -> `pow(2)` -> `mean` -> `rsqrt` -> `to(bf16)` -> `mul`) across 49 norm layers + recomputation (`~100` launches/step, contributing to the `39.7%` memory-bound elementwise kernel bucket and `cudaLaunchKernel` overhead).
- **Prototype**: `src/torchturbo/ops/providers/cuda/rms_norm.py` (`impl_name="torch_fused_rms_norm"`, opt-in via `ops.overrides.rms_norm: torch_fused_rms_norm`) backed by native `torch.nn.functional.rms_norm`.
- **Incremental Ablation (`mfu_opt` vs `mfu_gmm`, `2048`, 3 runs)**: Step time `0.7141 s -> 0.6984 s`, throughput **`5,735.6 -> 5,864.8 tok/s` (`+2.25%` incremental, `+53.12%` total over baseline)**, MFU **`1.94% -> 1.96%` (`+0.69 pp` total)**, BF16 forward/grad rel L2 `0.28%–0.32%`.
- **Recommendation**: **Merge** as opt-in CUDA op provider.

#### Opportunity 3 (Profiler-Evidenced Future Priority — Not Yet Merged): Eliminating Remaining MoE Routing Host Syncs (`aten::item`) & Dynamic-Shape `TorchCompileSwiGLU` / Batch Scaling
- **Profiler Evidence**: Even after `torch_grouped_mm` + `torch_fused_rms_norm`, the post-optimization trace still shows:
  1. `28` `aten::item` / `_local_scalar_dense` calls taking **`45.86 ms`** (`~6.5%` of optimized step time) in MoE EP token-dispatch metadata exchange (`_AllToAll` split sizes) and loss logging;
  2. `58.8%` remaining GPU idle bubble at `mbs=1, seq_len=2048` (`4,096` global tokens/step) because `Ling-3.0-tiny` only activates ~1.2B parameters per token (small GEMM dimensions `[M_e, 1536] × [1536, 1024]` where `M_e ≈ 128` tokens/expert). Doubling packed `seq_len` to `4096` immediately lifts `combined` MFU from **`1.69% -> 3.34%`** (`9,439.4 tok/s`, almost 2× MFU) because fixed host/dispatch overhead amortizes over 2× tokens.
  3. `src/torchturbo/ops/providers/cuda/swiglu.py` (`TorchCompileSwiGLU`) invokes `torch.compile(_torch_swiglu)` without `dynamic=True`, risking guard recompiles when MoE routed token counts fluctuate across steps.
- **Next Priorities**: (P1) Move `AllToAll` split sizes to async padded/CUDA-graph-friendly dispatch; (P2) Increase packed sequence length (`4096`–`8192`) or micro-batch size using the `6.75 GiB` VRAM headroom freed by `SelectiveHybridAdamW`; (P3) Add `dynamic=True` to `TorchCompileSwiGLU` and benchmark CUDA Graph capture for fixed-shape dense/attention subgraphs.

---

## 6. MFU / HFU Accounting Verification

- **Formula Source**: `src/torchturbo/models/bailing_hybrid/mfu.py` (`BailingHybridMfuRecipe`) + `src/torchturbo/engine/metrics/mfu_estimator.py`.
- **Exact Architecture Accounting (Not Dense Total-Param Approximation)**:
  - Active routed experts: `top_k=8` out of `num_experts=128` (`moe_intermediate_size=512`) + `1` shared expert (`moe_shared_expert_intermediate_size=512`) across 23 MoE layers + 1 dense FFN layer (`intermediate_size=4608`).
  - Hybrid attention: 18 KDA linear-attention layers (`O(S)`, `head_dim=128`, `conv_k=4`, `no_kda_lora=true`) + 6 MLA layers (`O(S^2)`, `q_lora_rank=256`, `kv_lora_rank=512`).
  - MTP: `num_nextn_predict_layers=0` (`mtp.enabled=false`), so MTP FLOPs = `0`.
  - Logits head: `vocab_size=157,184`, `hidden_size=1536`.
- **Hardware Peak**: Explicitly set `engine_config.mfu.card: h100` (`989 TFLOP/s` non-sparse BF16 Tensor Core peak per GPU; `1,978 TFLOP/s` across 2× H100 — never using default H20 peak).
- **DP/EP/SP Deduplication**: Each DP rank processes its local packed sequence (`seq_len` tokens); EP shards experts across `ep_size=2` without duplicating FLOPs/token; `sp_size=1` introduces no SP division.
- **MFU vs HFU**: `MFU = 6 × fwd_flops / (step_time × card_peak)` (model FLOPs: 1× fwd + 2× bwd); `HFU = 8 × fwd_flops / (step_time × card_peak)` (`4/3× MFU`, explicitly accounting for full-layer activation recomputation in backward). Both baseline and optimized runs use the exact same untouched estimator and steady window (`steps 21..70`).

---

## 7. Correctness, 100+10 Stability & Regression Verification

### 7.1 Fixed-Input, Fixed-Weight Parity
Executed on real `Ling-3.0-tiny` safetensors weights (layer 1 & layer 23 experts + input RMSNorm, H100 GPU):
- **`TorchGroupedMM` vs `TorchGroupedMatmul` (64 local experts, imbalanced + empty experts)**:
  - Loss rel err: **`0.000000%`** (`<= 1%` PASS)
  - Forward rel L2: **`0.000000%`**
  - `dX` rel L2: **`0.000000%`**, `dW_fc1` rel L2: **`0.000000%`**, `dW_fc2` rel L2: **`0.000000%`** (`<= 5%` PASS)
- **`TorchFusedRMSNorm` vs `TorchRMSNorm` (layer 1 real weight, BF16)**:
  - Forward rel L2: **`0.2816%`**, `dX` rel L2: **`0.2860%`**, `dW` rel L2: **`0.3190%`** (`<= 5%` PASS)
- **`SelectiveHybridAdamW` vs `torch.optim.AdamW` (CUDA, 3 steps with global `clip_grad_norm_`)**:
  - Global `grad_norm` rel err: **`0.000000%`**
  - GPU-resident param update rel L2: **`0.000000%`**
  - Offloaded param update rel L2: **`6.81e-8`** (`< 0.00001%` PASS)

### 7.2 100-Step Training + Checkpoint Save + Process Restart + 10-Step Resume (`sft_tiny_gpu_combined.yaml`)
- **Steps `1..100` + Save (`checkpoint-100`)**: Zero NaN/Inf/OOM, steady peak **`53.49 GiB` alloc / `56.48 GiB` res**, checkpoint-save peak **`53.49 GiB` alloc / `56.48 GiB` res**, `med_step_s = 0.7265 s` (`5,637.8 tok/s`), model DCP saved in `20.33 s` (`497` entries), optimizer DCP saved in `36.55 s`, verified non-zero L2 weight updates across all sampled backbone + GPU MoE + offloaded `layer 23` MoE expert weights (`layer23.mlp.experts.fc1_linear` `l2_delta = 6.14e-4`).
- **Process Restart + Resume (`101..110`)**: Reloaded model DCP (`7.94 s`) and hybrid optimizer DCP (`14.30 s`, restoring both 466 GPU DTensor states and 8 CPU pinned states cleanly); continued steps `101..110` cleanly (`loss 0.4498 -> 0.2979`, `grad_norm 1.554`, `53.52 GiB` alloc / `56.72 GiB` res, `5,474.7 tok/s`, zero NaN/Inf/OOM).

### 7.3 Unit & Regression Test Suite
```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=src pytest -q \
  tests/unit_tests/ops/test_grouped_matmul.py \
  tests/unit_tests/ops/test_rms_norm_cuda.py \
  tests/unit_tests/engine/backends/fsdp2/test_selective_hybrid_adamw.py \
  tests/unit_tests/models/bailing_hybrid/ \
  tests/unit_tests/engine/test_checkpoint_metadata.py
# Result: 75 passed in 9.94s
```

---

## 8. Reproducible Commands & Recommended Configuration

```bash
# 1. Run recommended production training config (sft_tiny_gpu_combined.yaml)
TT_CONFIG=scripts/runs/bailing_v3/sft_tiny_gpu_combined.yaml \
SEQ_LEN=2048 MAX_STEPS=100 SAVE_STEPS=100 \
bash scripts/runs/bailing_v3/swift_sft_tiny_gpu.sh

# 2. Run standalone memory-optimization or MFU-optimization ablations
TT_CONFIG=scripts/runs/bailing_v3/sft_tiny_gpu_mem_opt.yaml bash scripts/runs/bailing_v3/swift_sft_tiny_gpu.sh
TT_CONFIG=scripts/runs/bailing_v3/sft_tiny_gpu_mfu_gmm.yaml bash scripts/runs/bailing_v3/swift_sft_tiny_gpu.sh
TT_CONFIG=scripts/runs/bailing_v3/sft_tiny_gpu_mfu_opt.yaml bash scripts/runs/bailing_v3/swift_sft_tiny_gpu.sh
```

**Recommended Configuration & Limitations**:
- Use `sft_tiny_gpu_combined.yaml` (`SelectiveHybridAdamW` + `torch_grouped_mm` + `torch_fused_rms_norm`) when running full-parameter BF16 SFT on 80GB-class GPUs with `>= 32 GiB` spare host RAM and PCIe Gen4/Gen5 host links.
- Every optimization is independently toggleable (`backend_config.cpu_offload.enabled: false` and/or removing `ops.overrides`).
- **Limitations**: `SelectiveHybridAdamW` trades `~11.4 GiB/rank` of host RAM and 16 CPU threads for `6.75 GiB/rank` of GPU VRAM; on hosts with slow PCIe Gen3 or heavily contended CPU cores, `offload_ratio` or `cpu_adam_threads` should be tuned down (or `torch_grouped_mm` + `torch_fused_rms_norm` used standalone via `sft_tiny_gpu_mfu_opt.yaml` when VRAM is not tight).

---

## 9. AI Usage Summary

- **AI-assisted exploration & implementation**:
  1. **Profiling & bottleneck analysis**: Assisted in analyzing PyTorch Profiler JSON (`traceEvents`) and CUDA Memory Snapshots to quantify GPU active vs. idle bubble ratios (`30.0%` vs. `70.0%`), kernel launch counts, and per-component memory footprints (weights, gradients, optimizer state).
  2. **Optimization prototypes & tests**: Assisted in implementing `TorchGroupedMM` (native `F.grouped_mm` with `_ContiguousGradOutput`), `TorchFusedRMSNorm` (`F.rms_norm`), and `SelectiveHybridAdamW` (FSDP2 async gradient D2H + background CPU AdamW + forward sync hooks scheduled `forward_prefetch_depth + 1` layers ahead), together with DCP save/resume support and unit tests.
- **Manual & hardware verification**:
  1. All reported performance figures come from 24 independent full runs on 2× H100 80GB GPUs (`20 warmup + 50 steady`, profiler/snapshot disabled, slowest-rank CUDA-synchronized wall time).
  2. Numerical parity was verified against real `Ling-3.0-tiny` safetensors weights (`0.00%` / `0.28%–0.32%` / `6.81e-8`), and `sft_tiny_gpu_combined.yaml` completed full 100-step save + process-restart `101..110` resume (catching and fixing a fresh-optimizer GPU state-shell preallocation bug during DCP resume).
  3. All 75 unit and regression tests passed on H100 CUDA.
- **Rejected AI suggestions**:
  1. **Lowering `reduce_dtype` to BF16 or compressing AdamW moments to BF16/8-bit**: Violates `#89` precision constraints; rejected in favor of strict FP32 gradient reduction and FP32 AdamW moments.
  2. **Relying solely on `loss_chunk.chunk_size` or activation recomputation for `-10%` memory**: CUDA snapshots proved activations + chunked loss account for only `0.51 GiB` (`0.8%`), far below the `>= 10%` (`6.02 GiB`) requirement; pivoted to selective async offload of static expert states.
  3. **Enabling full `AdamWSwap` (`mode: optimizer`)**: Measured `-53.0%` throughput drop (`3,770.9 -> 1,773.6 tok/s`), far exceeding the `<= 5%` throughput budget; retained only as a negative control.
  4. **In-backward optimizer step without global grad-norm clipping**: Would alter `max_grad_norm=1.0` semantics (measured `grad_norm` lies in `1.5–4.3`, where clipping is actively applied); rejected.
