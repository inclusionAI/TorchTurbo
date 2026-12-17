# Ling-3.0-tiny (Bailing-MoE-V3) CUDA SFT Guide

This guide documents end-to-end single-node CUDA BF16 full-parameter text SFT for **`inclusionAI/Ling-3.0-tiny`** using **ms-swift + TorchTurbo** (`turbo_bailing_hybrid`, `ling_v3` template), reusing the shared `bailing_hybrid` implementation.

## Container & Dependencies (CUDA x86_64)

Build the open-source CUDA image (aligned with `docker/npu/Dockerfile_aarch64`, including `torch==2.10.0` and `flash-linear-attention@954438d1`):

```bash
docker build \
    --platform linux/amd64 \
    -f docker/cuda/Dockerfile_x86_64 \
    -t torchturbo:cuda-x86_64 \
    .
```

Inside the container, install `ms-swift` and Bailing-MoE-V3 dependencies before launching SFT:

```bash
bash scripts/runs/bailing_v3/install_swift_deps.sh
```

## Key Differences vs. `Ling-3.0-flash` NPU Guide

| Item | `Ling-3.0-flash` NPU (`README_NPU.md` / `sft.yaml`) | `Ling-3.0-tiny` CUDA (`sft_tiny_cuda.yaml`) |
| --- | --- | --- |
| Device & Collectives | Ascend 910C NPU (`HCCL`, `set_env.sh`, 16 NPUs) | NVIDIA CUDA GPU (`NCCL`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, 2× H100 80GB) |
| Model Architecture | Bailing-MoE-V3 Flash (with MTP layers) | 24 layers (18 KDA + 6 MLA, `layer_group_size=4`), 1 dense + 23 MoE layers (128 routed experts, top-8, 1 shared expert), `hidden_size=1536`, `vocab_size=157184` |
| MTP Layers (`num_nextn_predict_layers`) | `> 0` (`mtp.enabled: true`, `loss_scaling_factor: 0.1`) | **`0`** (no MTP weights in checkpoint; `mtp.enabled: false`, `loss_scaling_factor: 0.0`) |
| Parallelism (`sp_size` / `ep_size`) | `sp_size: 2`, `ep_size: 8` | `sp_size: 1`, `ep_size: 2` (FSDP2 `full_shard` + EP=2 across 2× 80GB GPUs) |
| Activation Checkpointing | `use_reentrant: true` | `use_reentrant: false` |
| MFU Hardware Card | Default NPU `910c` (`376 TFLOP/s`) | Explicit `mfu.card: h100` (`989 TFLOP/s` BF16 dense peak) |

## Minimum Verified Hardware & Software

- **Hardware**: 2× NVIDIA H100 80GB HBM3 (`NV18` NVLink interconnect, 81,559 MiB/GPU), Linux x86_64 (`5.15.0-126-generic`), NVIDIA Driver `580.173.02`.
  - Steady-state peak memory at `max_length=2048`, `micro_batch_size=1`, `ep_size=2`, `loss_chunk.enabled=true`: **`60.22 GiB` allocated / `63.17 GiB` reserved** per GPU (fits comfortably on 2× 80GB GPUs).
- **Verified Software Stack**:
  - Python `3.12.15`, PyTorch `2.14.0+cu130` (CUDA `13.0`, NCCL `2.30.7`), Triton `3.8.0`
  - `transformers==5.9.0`, `ms-swift==4.4.2`, `peft==0.18.0`, `accelerate==1.11.0`, `trl==0.29.0`, `binpacking==1.5.2`, `safetensors==0.7.0`
  - `flash-attn==2.8.3+cu130torch2.14`, `flash-linear-attention==0.6.1` (`fla-core==0.6.1`)

## 1. Model and Dataset Preparation

```bash
# Download real Ling-3.0-tiny weights (verified revision: 9a98e35fe1c9ee255f78dd64771c7ae15a799481)
hf download inclusionAI/Ling-3.0-tiny --local-dir /path/to/models/Ling-3.0-tiny

# Download official science.jsonl dataset (159,740 rows; SHA256: 777d4d69f3a7aec7a255857f07403565a0c6defbfd473d17b205cbd0730b6bb0)
hf download a-m-team/AM-Thinking-v1-Distilled \
  --repo-type dataset \
  --include "science.jsonl" \
  --local-dir /path/to/datasets/AM-Thinking-v1-Distilled
```

## 2. Dependency Installation (CUDA)

```bash
pip install "torch>=2.10.0" omegaconf pyyaml safetensors tensorboard \
  ms_swift==4.4.2 transformers==5.9.0 peft==0.18.0 accelerate==1.11.0 \
  trl==0.29.0 binpacking==1.5.2 flash-linear-attention==0.6.1
# Install FlashAttention-2 wheel matching your PyTorch/CUDA/Python ABI
pip install flash-attn --no-build-isolation
```

> **Note**: Remove any conflicting `kernels` package if `transformers==5.9.0` reports missing kernel revision metadata. TorchTurbo's `fla` adapters now support both `fla<0.6` (`fla.modules.convolution`, `fla.modules.fused_norm_gate`) and `fla>=0.6` (`fla.modules.causal_conv1d`, `fla.modules.norm.fused_norm_gate`).

## 3. Launch 100-Step Full-Parameter BF16 SFT

```bash
CUDA_VISIBLE_DEVICES=0,2 \
MODEL=/path/to/models/Ling-3.0-tiny \
DATASET=/path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
OUTPUT_DIR=/path/to/runs/ling_tiny_cuda_100 \
GPUS_PER_NODE=2 \
SEQ_LEN=2048 \
MICRO_BATCH_SIZE=1 \
GRAD_ACCUM=1 \
MAX_STEPS=100 \
SAVE_STEPS=100 \
SEED=42 DATA_SEED=42 \
bash scripts/runs/bailing_v3/swift_sft_tiny_cuda.sh
```

To collect per-rank synchronized step times, phase-separated CUDA peak memory (`init`, `steady`, `checkpoint`), and backbone/MoE parameter update L2 deltas, set `RUN_SWIFT=scripts/runs/bailing_v3/run_swift_bench.py` and `TORCHTURBO_BENCH_JSON=/path/to/bench.json`.

## 4. Save and Resume Verification (`100 -> 110`)

```bash
CUDA_VISIBLE_DEVICES=0,2 \
MODEL=/path/to/models/Ling-3.0-tiny \
DATASET=/path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
OUTPUT_DIR=/path/to/runs/ling_tiny_cuda_resume_110 \
GPUS_PER_NODE=2 \
SEQ_LEN=2048 \
MICRO_BATCH_SIZE=1 \
GRAD_ACCUM=1 \
MAX_STEPS=110 \
SAVE_STEPS=110 \
SEED=42 DATA_SEED=42 \
RESUME_FROM_CHECKPOINT=/path/to/runs/ling_tiny_cuda_100/v0-<timestamp>/checkpoint-100 \
bash scripts/runs/bailing_v3/swift_sft_tiny_cuda.sh
```

## 5. Numerical Parity Verification

```bash
# End-to-end 24-layer FSDP2 vs TorchTurbo FSDP2 loss parity
python scripts/runs/bailing_v3/verify_tiny_cuda_parity.py \
  --mode prepare --model $MODEL --dataset $DATASET --work-dir /tmp/parity
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0,2 \
  torchrun --nproc_per_node=2 scripts/runs/bailing_v3/verify_tiny_cuda_parity.py \
  --mode reference --model $MODEL --work-dir /tmp/parity
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0,2 \
  torchrun --nproc_per_node=2 scripts/runs/bailing_v3/verify_tiny_cuda_parity.py \
  --mode torchturbo --model $MODEL --work-dir /tmp/parity

# Per-module BF16 gradient parity (RMSNorm, MoELayer, KDA, chunk_loss) + MTP toggle check
CUDA_VISIBLE_DEVICES=0 MODEL=$MODEL \
  python scripts/runs/bailing_v3/verify_tiny_cuda_modules_and_mtp.py
```

See [TINY_CUDA_SFT_REPORT.md](TINY_CUDA_SFT_REPORT.md) for full experimental results, loss curves, resume logs, parity tables, and baseline metrics.
