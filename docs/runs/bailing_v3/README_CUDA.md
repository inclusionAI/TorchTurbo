# Bailing-MoE-V3 (`Ling-3.0-tiny`) CUDA SFT Guide

This guide covers end-to-end Linux single-node CUDA BF16 full-parameter text SFT for
`inclusionAI/Ling-3.0-tiny` using TorchTurbo (`turbo_bailing_hybrid`) and `ms-swift`.

## Differences from the `Ling-3.0-flash` NPU Example

Compared to [README_NPU.md](README_NPU.md) (`Ling-3.0-flash` on Ascend NPU):

| Item | `Ling-3.0-flash` NPU (`swift_sft.sh` / `sft.yaml`) | `Ling-3.0-tiny` CUDA (`swift_sft_cuda.sh` / `sft_cuda.yaml`) |
| --- | --- | --- |
| Model | `inclusionAI/Ling-3.0-flash` | `inclusionAI/Ling-3.0-tiny` (7.89B total, ~1.3B active, 24 layers = 18 KDA + 6 MLA, 128 routed experts top-8 + 1 shared expert) |
| Device / collective backend | Ascend NPU / HCCL (`source /usr/local/Ascend/...`, `NPUS_PER_NODE=16`) | NVIDIA CUDA / NCCL (`GPUS_PER_NODE`, `PYTORCH_CUDA_ALLOC_CONF`) |
| Default parallelism | `sp_size=2`, `ep_size=8` (16 NPUs) | `sp_size=1`, `ep_size=1` with FSDP2 (configurable via `GPUS_PER_NODE` / `--tt_ep_size` / `--tt_sp_size`) |
| Default sequence length | `32768` | `2048` |
| MTP configuration | `mtp.enabled=true`, `loss_scaling_factor=0.1` | `mtp.enabled=false`, `loss_scaling_factor=0.0` (`Ling-3.0-tiny` has `num_nextn_predict_layers=0`) |
| Optimizer offload | Disabled | `cpu_offload: {enabled: true, mode: optimizer, optimizer_memory_fraction: 0.8}` by default for 40GB GPUs (can be disabled on >=80GB GPUs with enough total VRAM) |
| KDA / Attention kernels | AscendC providers (`fla_npu`) | `flash-attn` (`flash_attention_2`) + `fla-core` (`chunk_kda`, `causal_conv1d`, `rms_norm_gated`) |

## Model and Dataset Preparation

Install `huggingface_hub` (set `export HF_ENDPOINT=https://hf-mirror.com` if needed) and download
the weights and `science.jsonl` dataset on the Linux training host:

```bash
pip install -U huggingface_hub

# Model weights (pinned revision used for verification: 9a98e35fe1c9ee255f78dd64771c7ae15a799481)
hf download inclusionAI/Ling-3.0-tiny \
    --revision 9a98e35fe1c9ee255f78dd64771c7ae15a799481 \
    --local-dir /path/to/models/Ling-3.0-tiny

# Science SFT dataset
hf download a-m-team/AM-Thinking-v1-Distilled \
    --repo-type dataset \
    --include "science.jsonl" \
    --local-dir /path/to/datasets/AM-Thinking-v1-Distilled
```

## Dependency Installation (Linux + CUDA)

Create an isolated Python 3.11+ environment and install TorchTurbo, `ms-swift`, `fla-core`, and
`flash-attn`:

```bash
conda create -y -n torchturbo python=3.11
conda activate torchturbo

# Base PyTorch 2.10.0 + ms-swift 4.4.2 + transformers 5.9.0 stack
bash scripts/runs/deps/swift_deps.sh
pip install --no-build-isolation --no-deps -e ".[dev]"

# KDA linear-attention kernels (both fla-core <0.6 and >=0.6 layouts are supported)
pip install einops fla-core

# FlashAttention-2 matching PyTorch 2.10 + CUDA 12.8 + Python 3.11
# Use a matching prebuilt wheel or build from source for your CUDA/PyTorch ABI.
pip install --no-deps <matching-flash_attn-wheel-for-cu128-torch2.10-cp311.whl>
```

> Note:
> - Do not run `scripts/runs/bailing_v3/install_swift_deps.sh` on shared multi-user machines
>   without review, as it clears `~/.cache/` and `~/.triton/`.
> - If `kernels>=0.13` (for example `0.19.1`) is present in the environment alongside
>   `transformers==5.9.0`, importing Transformers on CUDA raises
>   `ValueError: Either a revision or a version must be specified.` inside
>   `transformers.integrations.hub_kernels`. Uninstall the optional `kernels` package
>   (`pip uninstall -y kernels`) or pin a compatible release.

## Launching CUDA Full-Parameter SFT

All paths, card counts, sequence length, and engine config can be overridden via environment
variables:

```bash
MODEL=/path/to/models/Ling-3.0-tiny \
DATASET=/path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
OUTPUT_DIR=/path/to/outputs/ling_tiny_cuda_sft \
GPUS_PER_NODE=2 \
SEQ_LEN=2048 \
MAX_STEPS=100 \
SAVE_STEPS=50 \
bash scripts/runs/bailing_v3/swift_sft_cuda.sh
```

To collect synchronized step time, effective and supervised tokens/s, per-rank peak
allocated/reserved GPU memory, per-rank optimizer/scheduler state, and initial-vs-final
backbone/MoE parameter update deltas without drifting flags from the main launcher, set
`PROBE_FILE` on the same command:

```bash
MODEL=/path/to/models/Ling-3.0-tiny \
DATASET=/path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
OUTPUT_DIR=/path/to/outputs/ling_tiny_cuda_sft \
GPUS_PER_NODE=2 \
SEQ_LEN=2048 \
MAX_STEPS=110 \
SAVE_STEPS=100 \
PROBE_FILE=/path/to/outputs/ling_tiny_cuda_sft/probe_train.jsonl \
PROBE_OVERWRITE=true \
bash scripts/runs/bailing_v3/swift_sft_cuda.sh
```

Summarize probe JSONL files into `loss_curve.csv` and `baseline_summary.json` (CPU-only, stdlib):

```bash
python scripts/runs/bailing_v3/measure_cuda_baseline.py summarize \
    --probe-files /path/to/outputs/ling_tiny_cuda_sft/probe_train.jsonl \
    --warmup-steps 10 \
    --output-dir /path/to/outputs/ling_tiny_cuda_sft/summary
```

## Saving and Resuming from Checkpoint

To resume from a saved checkpoint (for example `checkpoint-100`) in a new process under the same
`MAX_STEPS` cosine schedule horizon:

```bash
MODEL=/path/to/models/Ling-3.0-tiny \
DATASET=/path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
OUTPUT_DIR=/path/to/outputs/ling_tiny_cuda_sft_resume \
GPUS_PER_NODE=2 \
SEQ_LEN=2048 \
MAX_STEPS=110 \
SAVE_STEPS=100 \
RESUME_FROM_CHECKPOINT=/path/to/outputs/ling_tiny_cuda_sft/checkpoint-100 \
PROBE_FILE=/path/to/outputs/ling_tiny_cuda_sft_resume/probe_resume.jsonl \
PROBE_OVERWRITE=true \
bash scripts/runs/bailing_v3/swift_sft_cuda.sh
```

## Numerical Alignment Verification

Run CPU config, safetensors shard, `ling_v3` template/masking, and `bridge_packed_inputs` packing
verification:

```bash
python scripts/runs/bailing_v3/verify_cuda_alignment.py \
    --check-template-only \
    --model /path/to/models/Ling-3.0-tiny \
    --dataset /path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
    --output-dir /path/to/outputs/ling_tiny_alignment
```

Run distributed CUDA loss, routing-flip, and gradient alignment against the upstream non-TorchTurbo
PyTorch FSDP2 model loaded from the same weights (enforces hard acceptance gates and exits non-zero
on all ranks if any gate fails):

```bash
torchrun --nproc_per_node=2 scripts/runs/bailing_v3/verify_cuda_alignment.py \
    --model /path/to/models/Ling-3.0-tiny \
    --dataset /path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
    --tt-config scripts/runs/bailing_v3/sft_cuda.yaml \
    --seq-len 1024 \
    --seed 42 \
    --output-dir /path/to/outputs/ling_tiny_alignment
```

## Verified Hardware & Baseline Results

### Verified Environment

- **Hardware (minimum verified resource configuration)**: `2 x NVIDIA A100-PCIE-40GB` (39.49 GiB
  usable VRAM/GPU) with `sft_cuda.yaml` (`sp_size=1`, `ep_size=1`, FSDP2 `reshard_after_forward=true`,
  `cpu_offload={enabled: true, mode: optimizer, optimizer_memory_fraction: 0.8}`,
  `activation_checkpointing={enabled: true, use_reentrant: false}`, `loss_chunk={enabled: true, chunk_size: 1024}`).
  On 80GB-class GPUs with sufficient aggregate VRAM, `cpu_offload.enabled` can be set to `false`.
- **Software stack**: PyTorch `2.10.0+cu128`, CUDA `12.8`, Transformers `5.9.0`, `ms-swift` `4.4.2`,
  `fla-core` `0.6.1`, `flash-attn` `2.8.3+cu128torch2.10`.
- **Resolved CUDA operators**: `causal_conv1d=fla_causal_conv1d`, `kda=fla_kda`,
  `cross_entropy_loss=flash_attn_cross_entropy_loss`, `grouped_matmul=torch_grouped_matmul`,
  `moe_permutation=torch_moe_mask_permutation`, `moe_unpermutation=torch_moe_mask_unpermutation`,
  `rms_norm=torch_rms_norm`, `swiglu=torch_compile_swiglu`.
- **Model checkpoint**: `inclusionAI/Ling-3.0-tiny` (`9a98e35fe1c9ee255f78dd64771c7ae15a799481`,
  `9283` keys across `32` shards, `0` MTP keys).

### Numerical Alignment (2 x A100-40GB, BF16, Sample #0, 833 tokens / 197 supervised next-tokens)

Acceptance verdict: **`PASS`** (`all_moe_layers_pinned=True` across 23/23 MoE layers, `0` zero-grad
routed experts, `33/33` E2E gradient coverage):

| Alignment View | Loss Ref | Loss TT | Loss Rel Err / Layer Out & `dx` | Max Grad Rel L2 | Median Grad Rel L2 | Coverage | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 1. Isolated L0 (KDA+Dense) | - | - | `out=0.0116%`, `dx=0.1697%` | `0.1908%` | `0.0820%` | 20/20 | All <= 5%: `True` |
| 2. Isolated L1 (KDA+MoE) | - | - | `out=0.3135%`, `dx=0.6724%` | `0.6781%` | `0.5873%` | 24/24 | All <= 5%: `True` (`0/833` flips) |
| 3. Isolated L3 (MLA+MoE) | - | - | `out=0.9857%`, `dx=2.0080%` | `3.5388%` | `2.0168%` | 19/19 | All <= 5%: `True` (`15/833` flips) |
| 4. Full 24L E2E (Pinned Routing) | `0.668280` | `0.667618` | `0.0991%` | `5.9264%` | `4.5601%` | 33/33 | Loss <= 1%: `True`, 28/33 <= 5% |
| 5. Full 24L E2E (Free Routing) | `0.668280` | `0.673182` | `0.7335%` | `21.8343%` | `13.3484%` | 33/33 | Loss <= 1%: `True` (cascaded MoE flips `L1 0.60% -> L23 27.01%`) |

### 110-Step BF16 Full-Parameter SFT Baseline & Fixed-Horizon Resume Equivalence (2 x A100-40GB)

Measured via `swift_sft_cuda.sh` with `PROBE_FILE` enabled on a deterministic 5,000-row slice of
`science.jsonl` (`head -n 5000`, `85,519,260` bytes, SHA256
`06fe977dd3248ac26d4a69cab9528201a6316e3d4e93743d648c649e57df1830`, `SEQ_LEN=2048`, `PACKING=true`,
`MAX_STEPS=110`, `SAVE_STEPS=100`, `SEED=42`, `DATA_SEED=42`):

| Metric | Measured Value (Steps 11-110 Steady State, 100 Steps) |
| --- | --- |
| Step time (mean / median) | `5.4186 s` / `5.3048 s` (callback step window) |
| Effective throughput (mean / median / aggregate) | `700.22 tok/s` / `698.99 tok/s` / `698.64 tok/s` |
| Supervised throughput (aggregate, `labels[:, 1:] != -100`) | `571.14 tok/s` |
| MFU (mean / median, A100) | `0.7977%` / `0.8069%` |
| Peak CUDA allocated memory per rank | `[30.85, 30.85] GiB` |
| Peak CUDA reserved memory per rank | `[35.76, 35.68] GiB` |
| Training loss trajectory | `0.6070` (step 1) -> `0.5607` (step 10) -> `0.4983` (step 60) -> `0.4562` (step 100) -> `0.5350` (step 110) |
| Gradient norm (steady mean / max) & numerical errors | `2.1604` / `3.0389`; `0` NaN / Inf |
| Representative backbone/MoE parameter updates | `9/9` matched, `9/9` updated (embedding, KDA, dense MLP, MoE router, shared expert, `fc1_linear`, `fc2_linear`, MLA, `lm_head`) |

#### Fresh-Process Checkpoint Resume Equivalence (`checkpoint-100 -> 110`, Same `MAX_STEPS=110`)

Resuming `checkpoint-100` in a fresh `torchrun` process reloaded `model_distcp` in `6.69 s` (497
entries) and `optimizer_distcp` in `10.62 s`. At `train_begin`, both ranks restored
`global_step=100`, `min_optimizer_step=max_optimizer_step=100` across `474/474` state parameters
per rank, `scheduler_last_epoch=100`, and `lr=3.2413e-7` (mid-cosine decay, matching step 100
exactly). Across all 10 resumed steps (`101-110`):

- **Batch & schedule identity**: `10/10` exact `num_effective_tokens` matches, `10/10` exact
  `num_supervised_tokens` matches, `10/10` bit-identical `lr_before_step` and `lr_after_step`
  (`3.2413e-7 -> 1.0000e-7`).
- **Trajectory equivalence**: step-by-step loss relative difference vs uninterrupted training stayed
  within **`0.0010% - 0.3860%`** across all 10 steps (`0.535014` vs `0.533904` = `0.2075%` at step
  110); `9/9` representative backbone/MoE parameters updated cleanly during the resumed phase.
