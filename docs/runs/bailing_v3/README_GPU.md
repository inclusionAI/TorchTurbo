# Bailing-MoE-V3 GPU

## Container Setup (CUDA x86_64)

Build the open-source CUDA image (aligned with `docker/npu/Dockerfile_aarch64`, including `torch==2.10.0` and `flash-linear-attention@954438d1`):

```bash
docker build \
    --platform linux/amd64 \
    -f docker/cuda/Dockerfile_x86_64 \
    -t torchturbo:cuda-x86_64 \
    .
```

## Model and Dataset Preparation

Download `inclusionAI/Ling-3.0-tiny` and the `science.jsonl` dataset:

```bash
hf download inclusionAI/Ling-3.0-tiny --local-dir /path/to/models/Ling-3.0-tiny

hf download a-m-team/AM-Thinking-v1-Distilled \
    --repo-type dataset \
    --include "science.jsonl" \
    --local-dir /path/to/datasets/AM-Thinking-v1-Distilled
```

## Training Examples

| Stage | Model | Dataset | Engine config |
|---|---|---|---|
| SFT | `inclusionAI/Ling-3.0-tiny` | `science.jsonl` | [sft_tiny_gpu.yaml](../../../scripts/runs/bailing_v3/sft_tiny_gpu.yaml) |

> Note: `Ling-3.0-tiny` ships with `num_nextn_predict_layers: 0`, so `mtp.enabled` is set to `false` in `sft_tiny_gpu.yaml` (default single-node setup: 2× 80GB GPUs with `ep_size=2`, `sp_size=1`, `mfu.card=h100`).

### SFT with ms-swift

```bash
# Install dependencies
bash scripts/runs/deps/gpu.sh
bash scripts/runs/bailing_v3/install_swift_deps.sh

# Run training
MODEL=/path/to/models/Ling-3.0-tiny \
DATASET=/path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
OUTPUT_DIR=/path/to/runs/ling_tiny_gpu \
GPUS_PER_NODE=2 \
bash scripts/runs/bailing_v3/swift_sft_tiny_gpu.sh
```

### Resume from Checkpoint

```bash
MODEL=/path/to/models/Ling-3.0-tiny \
DATASET=/path/to/datasets/AM-Thinking-v1-Distilled/science.jsonl \
OUTPUT_DIR=/path/to/runs/ling_tiny_gpu_resume \
GPUS_PER_NODE=2 \
MAX_STEPS=110 \
RESUME_FROM_CHECKPOINT=/path/to/runs/ling_tiny_gpu/v0-<timestamp>/checkpoint-100 \
bash scripts/runs/bailing_v3/swift_sft_tiny_gpu.sh
```
