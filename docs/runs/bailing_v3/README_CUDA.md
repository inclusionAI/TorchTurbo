# Bailing-MoE-V3 (`Ling-3.0-tiny`) CUDA SFT Guide

This guide covers end-to-end Linux single-node CUDA BF16 full-parameter text SFT for
`inclusionAI/Ling-3.0-tiny` using TorchTurbo (`turbo_bailing_hybrid`) and `ms-swift`.

## Differences from the `Ling-3.0-flash` NPU Example

The following table compares this CUDA configuration with
[README_NPU.md](README_NPU.md) (`Ling-3.0-flash` on Ascend NPU).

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

Install `huggingface_hub` and download the weights and `science.jsonl` dataset on the Linux
training host using the official Hugging Face endpoint.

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

For the 110-step baseline and fixed-horizon resume verification, create the deterministic
5,000-row slice used in the verified runs and check its SHA256 digest.

```bash
(
    set -e
    cd /path/to/datasets/AM-Thinking-v1-Distilled
    head -n 5000 science.jsonl > science_5000.jsonl
    echo '06fe977dd3248ac26d4a69cab9528201a6316e3d4e93743d648c649e57df1830  science_5000.jsonl' | sha256sum --check -
)
```

The expected output is `science_5000.jsonl: OK`. The verified slice contains `85,519,260`
bytes. If the checksum fails, investigate the dataset version before comparing results with
the published baseline. The standard 100-step training example uses the full `science.jsonl`.

## Dependency Installation (Linux + CUDA)

Create an isolated Python 3.11+ environment and install TorchTurbo, `ms-swift`, `fla-core`, and
`flash-attn`. Set `FLASH_ATTN_WHEEL` to the path of a local FlashAttention-2 wheel matching
your Python, CUDA, PyTorch, and C++ ABI versions.

```bash
conda create -y -n torchturbo python=3.11
conda activate torchturbo

# Base PyTorch 2.10.0 + ms-swift 4.4.2 + transformers 5.9.0 stack
bash scripts/runs/deps/swift_deps.sh
pip install --no-build-isolation --no-deps -e ".[dev]"

# KDA linear-attention kernels (verified with fla-core 0.6.1)
python -m pip install einops 'fla-core==0.6.1'

# FlashAttention-2 matching PyTorch 2.10 + CUDA 12.8 + Python 3.11
python -m pip install --no-deps "${FLASH_ATTN_WHEEL:?Set FLASH_ATTN_WHEEL to a matching local wheel}"
```

Both `fla-core <0.6` and `fla-core >=0.6` package layouts are supported. The verified
environment used `fla-core==0.6.1`. If a matching FlashAttention-2 wheel is unavailable,
build one from source for your CUDA/PyTorch ABI.

> **Installation notes**
>
> - Do not run `scripts/runs/bailing_v3/install_swift_deps.sh` on shared multi-user machines
>   without review, as it clears `~/.cache/` and `~/.triton/`.
> - With `kernels==0.19.1` installed alongside `transformers==5.9.0`, importing Transformers
>   on CUDA was observed to raise
>   `ValueError: Either a revision or a version must be specified.` inside
>   `transformers.integrations.hub_kernels`. If you encounter this conflict, uninstall the
>   optional `kernels` package (`pip uninstall -y kernels`) or pin a compatible release.

## Launching CUDA Full-Parameter SFT

All paths, card counts, sequence length, and engine config can be overridden via environment
variables.

### Standard 100-Step SFT

Run the standard training example on the full science dataset.

```bash
MODEL=/path/to/models/Ling-3.0-tiny \
DATASET=/path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
OUTPUT_DIR=/path/to/outputs/ling_tiny_cuda_sft_100 \
GPUS_PER_NODE=2 \
SEQ_LEN=2048 \
MAX_STEPS=100 \
SAVE_STEPS=50 \
bash scripts/runs/bailing_v3/swift_sft_cuda.sh
```

### 110-Step Probe Baseline

Set `PROBE_FILE` to collect synchronized step time, effective and supervised tokens/s,
per-rank peak allocated/reserved GPU memory, per-rank optimizer/scheduler state, and
initial-vs-final backbone/MoE parameter update deltas using the same training launcher.

Use the checksum-verified `science_5000.jsonl` slice and a separate output directory so
the baseline checkpoints remain independent of the standard 100-step run.

```bash
MODEL=/path/to/models/Ling-3.0-tiny \
DATASET=/path/to/datasets/AM-Thinking-v1-Distilled/science_5000.jsonl \
OUTPUT_DIR=/path/to/outputs/ling_tiny_cuda_baseline_110 \
GPUS_PER_NODE=2 \
SEQ_LEN=2048 \
PACKING=true \
PER_DEVICE_TRAIN_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=1 \
MAX_STEPS=110 \
SAVE_STEPS=100 \
SEED=42 \
DATA_SEED=42 \
PROBE_FILE=/path/to/outputs/ling_tiny_cuda_baseline_110/probe_train.jsonl \
PROBE_OVERWRITE=true \
bash scripts/runs/bailing_v3/swift_sft_cuda.sh
```

Summarize the probe JSONL file into `loss_curve.csv` and `baseline_summary.json` using
the CPU-only, standard-library summarizer.

```bash
python scripts/runs/bailing_v3/measure_cuda_baseline.py summarize \
    --probe-files /path/to/outputs/ling_tiny_cuda_baseline_110/probe_train.jsonl \
    --warmup-steps 10 \
    --output-dir /path/to/outputs/ling_tiny_cuda_baseline_110/summary
```

## Saving and Resuming from Checkpoint

**Fixed-horizon resume verification requires `checkpoint-100` from the `MAX_STEPS=110`
probe baseline above.** The standard 100-step run reaches the end of its learning-rate
schedule at step 100, so its checkpoint cannot reproduce the same scheduler boundary.

Keep the scheduler type and settings, `MAX_STEPS=110`, dataset slice, seeds, packing,
sequence length, and global batch size identical to the uninterrupted baseline. Both
examples use the launcher's default `cosine_with_min_lr` scheduler and a global batch
size of 2 (2 GPUs, per-device batch size 1, gradient accumulation 1).

Resume in a fresh process with a separate output directory.

```bash
MODEL=/path/to/models/Ling-3.0-tiny \
DATASET=/path/to/datasets/AM-Thinking-v1-Distilled/science_5000.jsonl \
OUTPUT_DIR=/path/to/outputs/ling_tiny_cuda_baseline_110_resume \
GPUS_PER_NODE=2 \
SEQ_LEN=2048 \
PACKING=true \
PER_DEVICE_TRAIN_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=1 \
MAX_STEPS=110 \
SAVE_STEPS=100 \
SEED=42 \
DATA_SEED=42 \
RESUME_FROM_CHECKPOINT=/path/to/outputs/ling_tiny_cuda_baseline_110/checkpoint-100 \
PROBE_FILE=/path/to/outputs/ling_tiny_cuda_baseline_110_resume/probe_resume.jsonl \
PROBE_OVERWRITE=true \
bash scripts/runs/bailing_v3/swift_sft_cuda.sh
```

## Numerical Alignment Verification

Run CPU config, safetensors shard, `ling_v3` template/masking, and `bridge_packed_inputs`
packing verification.

```bash
python scripts/runs/bailing_v3/verify_cuda_alignment.py \
    --check-template-only \
    --model /path/to/models/Ling-3.0-tiny \
    --dataset /path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
    --output-dir /path/to/outputs/ling_tiny_alignment
```

Run distributed CUDA loss, routing-flip, and gradient alignment against the upstream
non-TorchTurbo PyTorch FSDP2 model loaded from the same weights.

```bash
torchrun --nproc_per_node=2 scripts/runs/bailing_v3/verify_cuda_alignment.py \
    --model /path/to/models/Ling-3.0-tiny \
    --dataset /path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
    --tt-config scripts/runs/bailing_v3/sft_cuda.yaml \
    --seq-len 1024 \
    --seed 42 \
    --output-dir /path/to/outputs/ling_tiny_alignment
```

### Acceptance Gates and Diagnostic Metrics

`verify_cuda_alignment.py` exits non-zero on all ranks if any hard acceptance gate fails.
Diagnostic metrics help interpret numerical differences and do not independently determine
the acceptance verdict.

| Alignment View | Hard Acceptance Gates | Diagnostic Metrics |
| --- | --- | --- |
| Free-routing 24L E2E | Finite reference and TorchTurbo losses, `loss_rel_err <= 1%`, 100% gradient coverage (`33/33`) | E2E gradient errors and per-layer MoE routing disagreement rates |
| Pinned-routing 24L E2E | Finite reference and TorchTurbo losses, `loss_rel_err <= 1%`, 100% gradient coverage (`33/33`), all `23/23` MoE layers confirmed pinned, `median_grad_rel_l2 <= 10%`, `max_grad_rel_l2 <= 15%`, finite `max_pinned_prob_abs_diff` | Count of gradients with relative L2 `<= 5%` |
| Isolated single layers (L0, L1, L3) | Exactly the expected layer set `{L0, L1, L3}`, 100% gradient coverage, finite relative L2 `<= 5%` for each layer output, input `dx`, and every parameter gradient, using the worst rank across all distributed ranks | MoE routing disagreement counts for L1 and L3 |

Free routing allows small numerical differences to change expert selection across successive
MoE layers. Pinned routing controls for those routing changes when evaluating E2E gradient
agreement.

## Verified Hardware & Baseline Results

### Verified Environment

- **Hardware (minimum verified resource configuration)** — `2 x NVIDIA A100-PCIE-40GB`
  (39.49 GiB usable VRAM/GPU) with `sft_cuda.yaml` (`sp_size=1`, `ep_size=1`, FSDP2
  `reshard_after_forward=true`,
  `cpu_offload={enabled: true, mode: optimizer, optimizer_memory_fraction: 0.8}`,
  `activation_checkpointing={enabled: true, use_reentrant: false}`,
  `loss_chunk={enabled: true, chunk_size: 1024}`).
  On 80GB-class GPUs with sufficient aggregate VRAM, `cpu_offload.enabled` can be set to `false`.
- **MFU reporting** — `sft_cuda.yaml` sets `engine_config.mfu.card: a100`. On other GPUs
  (for example, H100), set `engine_config.mfu.card` to the corresponding GPU model or
  disable MFU reporting to avoid misleading utilization figures.
- **Software stack** — PyTorch `2.10.0+cu128`, CUDA `12.8`, Transformers `5.9.0`,
  `ms-swift` `4.4.2`, `fla-core` `0.6.1`, `flash-attn` `2.8.3+cu128torch2.10`.
- **Resolved CUDA operators** — `causal_conv1d=fla_causal_conv1d`, `kda=fla_kda`,
  `cross_entropy_loss=flash_attn_cross_entropy_loss`, `grouped_matmul=torch_grouped_matmul`,
  `moe_permutation=torch_moe_mask_permutation`, `moe_unpermutation=torch_moe_mask_unpermutation`,
  `rms_norm=torch_rms_norm`, `swiglu=torch_compile_swiglu`.
- **Model checkpoint** — `inclusionAI/Ling-3.0-tiny`
  (`9a98e35fe1c9ee255f78dd64771c7ae15a799481`, `9283` keys across `32` shards, `0` MTP keys).

### Numerical Alignment (2 x A100-40GB, BF16, Sample #0, 833 tokens / 197 supervised next-tokens)

The recorded acceptance verdict was **`PASS`**, with `all_moe_layers_pinned=True` across
23/23 MoE layers, `0` zero-grad routed experts, and `33/33` E2E gradient coverage.

| Alignment View | Loss Ref | Loss TT | Loss Rel Err / Layer Out & `dx` | Max Grad Rel L2 | Median Grad Rel L2 | Coverage | Selected Checks and Diagnostics |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 1. Isolated L0 (KDA+Dense) | - | - | `out=0.0116%`, `dx=0.1697%` | `0.1908%` | `0.0820%` | 20/20 | All <= 5% (`True`) |
| 2. Isolated L1 (KDA+MoE) | - | - | `out=0.3135%`, `dx=0.6724%` | `0.6781%` | `0.5873%` | 24/24 | All <= 5% (`True`), `0/833` flips |
| 3. Isolated L3 (MLA+MoE) | - | - | `out=0.9857%`, `dx=2.0080%` | `3.5388%` | `2.0168%` | 19/19 | All <= 5% (`True`), `15/833` flips |
| 4. Full 24L E2E (Pinned Routing) | `0.668280` | `0.667618` | `0.0991%` | `5.9264%` | `4.5601%` | 33/33 | Loss <= 1% (`True`), 28/33 gradients <= 5% |
| 5. Full 24L E2E (Free Routing) | `0.668280` | `0.673182` | `0.7335%` | `21.8343%` | `13.3484%` | 33/33 | Loss <= 1% (`True`), cascaded MoE flips `L1 0.60% -> L23 27.01%` |

### 110-Step BF16 Full-Parameter SFT Baseline & Fixed-Horizon Resume Equivalence (2 x A100-40GB)

The baseline was measured via `swift_sft_cuda.sh` with `PROBE_FILE` enabled on a
deterministic 5,000-row slice of `science.jsonl` (`head -n 5000`, `85,519,260` bytes,
SHA256 `06fe977dd3248ac26d4a69cab9528201a6316e3d4e93743d648c649e57df1830`,
`SEQ_LEN=2048`, `PACKING=true`, `MAX_STEPS=110`, `SAVE_STEPS=100`, `SEED=42`,
`DATA_SEED=42`).

Steady-state metrics cover 100 steps after excluding the first 10 warmup steps.

| Metric | Window | Measured Value |
| --- | --- | --- |
| Step time (mean / median) | Steps 11-110 steady state | `5.4186 s` / `5.3048 s` (callback step window) |
| Effective throughput (mean / median / aggregate) | Steps 11-110 steady state | `700.22 tok/s` / `698.99 tok/s` / `698.64 tok/s` |
| Supervised throughput (aggregate, `labels[:, 1:] != -100`) | Steps 11-110 steady state | `571.14 tok/s` |
| MFU (mean / median, A100) | Steps 11-110 steady state | `0.7977%` / `0.8069%` |
| Peak CUDA allocated memory per rank | Full run (steps 1-110) | `[30.85, 30.85] GiB` |
| Peak CUDA reserved memory per rank | Full run (steps 1-110) | `[35.76, 35.68] GiB` |
| Training loss trajectory | Selected steps | `0.6070` (step 1) -> `0.5607` (step 10) -> `0.4983` (step 60) -> `0.4562` (step 100) -> `0.5350` (step 110) |
| Gradient norm (mean / max) | Steps 11-110 steady state | `2.1604` / `3.0389` |
| Numerical errors | Full run (steps 1-110) | `0` NaN / Inf |
| Representative backbone/MoE parameter updates | Full run (steps 1-110) | `9/9` matched, `9/9` updated (embedding, KDA, dense MLP, MoE router, shared expert, `fc1_linear`, `fc2_linear`, MLA, `lm_head`) |

#### Fresh-Process Checkpoint Resume Equivalence (`checkpoint-100 -> 110`, Same `MAX_STEPS=110`)

Resuming `checkpoint-100` in a fresh `torchrun` process reloaded `model_distcp` in `6.69 s`
(497 entries) and `optimizer_distcp` in `10.62 s`. At `train_begin`, both ranks restored
`global_step=100`, `min_optimizer_step=max_optimizer_step=100` across `474/474` state
parameters per rank, `scheduler_last_epoch=100`, and `lr=3.2413e-7` (mid-cosine decay,
matching step 100 exactly).

The comparison covered all 10 resumed steps (`101-110`).

- **Token-count & learning-rate agreement** — `10/10` exact `num_effective_tokens`
  matches, `10/10` exact `num_supervised_tokens` matches, and `10/10` bit-identical
  `lr_before_step` and `lr_after_step` (`3.2413e-7 -> 1.0000e-7`).
- **Loss trajectory agreement** — The step-by-step loss relative difference vs uninterrupted
  training stayed within **`0.0010% - 0.3860%`** across all 10 steps (`0.535014` vs
  `0.533904` = `0.2075%` at step 110). All `9/9` representative backbone/MoE parameters
  updated cleanly during the resumed phase.

These checks establish agreement in optimizer step and learning-rate metadata at the
checkpoint boundary, along with per-step token counts and learning rates after resumption.
They do not establish tensor-level identity of input batches or optimizer momentum buffers.
