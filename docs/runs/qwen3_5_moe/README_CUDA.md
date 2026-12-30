# Qwen3.5-MoE CUDA

This guide covers text SFT of Qwen3.5-35B-A3B with ms-swift on NVIDIA GPUs. For dataset details and common Hugging Face CLI usage, see the [NPU Training Guide](../README_NPU.md). Validation results are in [VALIDATION_CUDA.md](VALIDATION_CUDA.md).

## Requirements

- Linux, Python 3.11, CUDA 12.x with `nvcc` (needed to build FlashAttention)
- 4 × 80 GB GPUs with BF16 support (validated on A800 80 GB)
- Large host memory for CPU optimizer offload and checkpoint export (validated on a host with 512 GB)
- About 455 GiB of disk space per checkpoint (DCP model, optimizer state, and Hugging Face weights)

## Model Preparation

```bash
hf download Qwen/Qwen3.5-35B-A3B --local-dir /path/to/models/Qwen3.5-35B-A3B
```

The default model path is `/models/Qwen3.5-35B-A3B`. Set `MODEL` to use a different path.

## Dataset Preparation

This example uses [Science](../README_NPU.md#science). The default dataset path is `/datasets/AM-Thinking-v1-Distilled/science.jsonl`. Set `DATASET` to use a different path.

## Training Examples

### Text SFT with ms-swift

The engine config is [swift_text_sft_cuda.yaml](../../../scripts/runs/qwen3_5_moe/swift_text_sft_cuda.yaml). It trains all language model parameters with FSDP2 and BF16, freezes the vision tower and multimodal projector, and offloads optimizer states to the CPU.

```bash
# Install PyTorch
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
# Install dependencies
bash scripts/runs/qwen3_5_moe/install_swift_deps.sh
pip install datasets==4.8.4 flash-linear-attention==0.5.1
pip install --no-build-isolation flash-attn==2.8.3.post2
# Run training (with the default configuration)
OUTPUT_DIR=/path/to/output bash scripts/runs/qwen3_5_moe/swift_text_sft_cuda.sh
```

`datasets==4.8.4` is required because ms-swift 4.4.2 requires `datasets<4.8.5`, while the shared installer installs `5.0.1`.

Common variables:

| Variable | Default | Description |
|---|---|---|
| `OUTPUT_DIR` | required | Output directory |
| `NPROC_PER_NODE` | `4` | Number of GPUs |
| `SEQ_LEN` | `2048` | Maximum packed sequence length |
| `MAX_STEPS` | `110` | Total training steps |
| `SAVE_STEPS` | `100` | Checkpoint interval |

Extra arguments are passed to ms-swift. The YAML reports MFU against the A800 peak; on other GPUs append `--tt_card_name <card>` (for example `h100`).

### Resuming Training

```bash
OUTPUT_DIR=/path/to/output bash scripts/runs/qwen3_5_moe/swift_text_sft_cuda.sh \
    --resume_from_checkpoint /path/to/checkpoint-100 --resume_only_model false
```

`MAX_STEPS` is the total number of steps, so resuming from step 100 with the default runs 10 more steps.

## Troubleshooting

- **Training restarts from step 1 after resuming.** Make sure the checkpoint directory contains `trainer_state.json` and `--resume_only_model false` is set.
- **Out of host memory or disk space while saving.** Check free memory and the volume containing `OUTPUT_DIR`. Append `--tt_hf_export final` to export Hugging Face weights only at the end of training.
- **`Address already in use`.** Set `MASTER_PORT` to an unused port.
