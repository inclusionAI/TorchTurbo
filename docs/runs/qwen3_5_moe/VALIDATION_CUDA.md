# Qwen3.5-35B-A3B CUDA Text SFT Validation

Validation of [Issue #87](https://github.com/inclusionAI/TorchTurbo/issues/87) using the [CUDA guide](README_CUDA.md) with the default configuration.

## Environment

| Item | Value |
|---|---|
| Hardware | 4 × NVIDIA A800 80 GB PCIe, driver 595.91.07 |
| Software | Python 3.11.18, PyTorch 2.10.0+cu126, ms-swift 4.4.2, Transformers 5.9.0, FlashAttention 2.8.3.post2, flash-linear-attention 0.5.1 |
| TorchTurbo | `cccd6de` + this PR |
| Model | `Qwen/Qwen3.5-35B-A3B` @ `2508b24` |
| Dataset | `a-m-team/AM-Thinking-v1-Distilled` @ `186b575`, full `science.jsonl` |

## Configuration

| Item | Value |
|---|---|
| Trainable parameters | 34.66B language model parameters; vision tower and projector frozen |
| Parallelism | FSDP2, DP 4, EP 1, SP 1, activation checkpointing, CPU optimizer offload |
| Batch | `max_length=2048`, packing, micro-batch 1, grad accumulation 1, global batch 4 |
| Optimizer | AdamW, lr 1e-5 cosine to 1e-7, no warmup, betas (0.9, 0.95), weight decay 0.1, grad clip 1.0 |
| Seed | 42 (training and data) |

## Training

110 optimizer steps completed with checkpoints at steps 100 and 110. No OOM, NaN/Inf, or communication hang. Gradient norm ranged from 1.80 to 4.37. See the PR attachments for the training loss curve (`cuda_loss.png`) and per-step loss, gradient norm, and learning rate (`cuda_steps.csv`).

Parameter updates were checked at both checkpoints: sampled trainable tensors changed, and all 333 frozen tensors matched the initial weights.

## Save and Resume

A new process resumed from `checkpoint-100` and ran steps 101–110.

```text
[load] model DCP loaded from .../checkpoint-100/model_distcp in 24.83s (1026 entries)
[load] optimizer state loaded from .../checkpoint-100/optimizer_distcp in 59.80s
```

- Global step resumed at 101; learning rates for steps 101–110 matched the continuous run on all ranks.
- Adam `step` was 100 and checksums of sampled `exp_avg`/`exp_avg_sq` matched the state before saving.
- Loss over steps 101–110: max absolute difference 0.00076 versus the continuous run.

## Numerical Comparison

This PR does not modify model forward or backward code (see [Changes](#changes)). For reference, we compared one forward/backward pass against Transformers `Qwen3_5MoeForConditionalGeneration` with PyTorch FSDP2, using the same weights, BF16, seed, and the first four samples of `science.jsonl` (one per GPU).

| Run | Loss | Relative loss error |
|---|---:|---:|
| Transformers + FSDP2 | 0.47333 | — |
| TorchTurbo | 0.47443 | 0.23% |
| TorchTurbo (repeat) | 0.47181 | 0.55% vs. first run |

The loss error is within the suggested 1%. We also sampled 69 parameter gradients. Most exceeded 5% relative L2 error against Transformers, but two TorchTurbo runs with identical inputs also differed by up to 51% from each other, so the per-parameter 5% threshold does not distinguish implementation differences from run-to-run nondeterminism in this setting. We did not investigate further since the model code is unchanged.

## Performance and Memory

| Metric | Value |
|---|---|
| Step time (steps 2–100, excluding saves) | 55.9 s |
| Throughput | ~136 tokens/s (non-padding tokens, estimated from sample lengths) |

| Rank | Peak allocated (GiB) | Peak reserved (GiB) |
|---|---:|---:|
| 0 | 69.4567 | 77.9492 |
| 1 | 69.4567 | 77.9688 |
| 2 | 69.4567 | 78.0078 |
| 3 | 69.4567 | 77.9688 |

## Changes

| Change | Reason |
|---|---|
| AdamW workspace sizing counts free cached CUDA memory | With CPU offload, the workspace was sized from driver-free memory only (113 MiB), smaller than one state pair (1 GiB), and the first optimizer step failed |
| `empty_cache()` before DCP save on CUDA | The first save at step 100 failed with `NCCL Error 1: unhandled cuda error` when almost no driver-free memory was left; releasing the cache fixed it. The root cause was not confirmed |
| A800 entry in MFU table | MFU reporting |

## Tests

Related tests (AdamW offload, FSDP2 checkpoint, Qwen3.5-MoE, chunked loss, ms-swift launcher): 80 passed.
