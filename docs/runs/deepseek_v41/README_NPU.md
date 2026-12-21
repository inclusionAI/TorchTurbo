# DeepSeek V4.1 NPU

See the [NPU Training Guide](../README_NPU.md) for dataset preparation, container setup, and common training options.

## Model Preparation

Mount a DeepSeek V4.1 Flash BF16 checkpoint in the container with its model
config, tokenizer files, and indexed safetensors shards. The example uses a
six-layer checkpoint. Set `MODEL` to its in-container path.

```bash
export MODEL=/models/DeepSeek-V4.1-Flash-6layer
```

For a frozen Host Engram run, use `text_config.engram_host_offload=true`
and `text_config.train_engram=false` in the runtime model configuration.
Each node shares one copy of the frozen BF16 tables across its local ranks.
Reserve enough free space in `/dev/shm` for all tables on each node,
independent of EP size. For example, two tables with 768,022,850 rows in
total and 256 BF16 values per row require 366.22 GiB before overhead.
The Engram projections remain trainable. With activation checkpointing
enabled, each Engram is checkpointed independently of its decoder and
repeats the host lookup during backward.

The original 40-layer checkpoint can be loaded with `--tt_enable_mtp false`.
Its three MTP layers and their weights are skipped. TorchTurbo keeps the
40 decoder compression ratios in the runtime configuration and HF export.
Keep the original checkpoint configuration and files intact.

## Training Examples

Use separate environments for ms-swift 4.4.2 and LLaMA-Factory 0.9.5.
Swift's JSON preprocessor uses `datasets.features.Json` (tested with
`datasets==4.8.4`). LLaMA-Factory 0.9.5 checks for `datasets<=4.0.0`.
Install the appropriate framework and TorchTurbo before launching. On
Ascend, install DSV4.1-compatible CANN operators on every host. SP requires
Sparse MLA forward, backward and both metadata functions. Indexer KL also
requires Lightning Indexer and its KL kernels. The provider checks the
callable interfaces. Run the packed Sparse MLA test on the target image
to verify kernel compatibility before a multi-node run.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import acl, cann_ops_transformer, torch, torch_npu; assert torch.npu.is_available(); assert callable(cann_ops_transformer.compressor)'
python -m pytest -q tests/unit_tests/ops/npu/test_deepseek_v41_sparse_attention.py
```

Both launchers use [engine_sft.yaml](../../../scripts/runs/deepseek_v41/engine_sft.yaml)
and the `deepseek_v41` non-thinking chat template. Supply plain assistant
answers without role markers or thinking tags. Each conversation starts
with BOS, an optional `<｜System｜>` message, then user/assistant pairs.
The prompt ends in `<｜Assistant｜></think>`. Only answers and their EOS
tokens are supervised, including previous turns. The V4 templates differ
in system formatting or loss masking.

### Shared settings

Run from the repository root on each node. For example, with an
appropriately sized six-layer checkpoint, use two nodes of 16 NPUs.
Set `NODE_RANK` to 0 or 1 on the corresponding node and set `MASTER_ADDR`
to the address of node zero. Both are required for multi-node runs.
Keep all other settings and the shared output directory identical.

```bash
export NNODES=2 NPUS_PER_NODE=16 SP_SIZE=1 EP_SIZE=32
export NODE_RANK="${NODE_RANK:?Set this node index}" MASTER_ADDR="${MASTER_ADDR:?Set node zero address}"
export MASTER_PORT=29500 SEQ_LEN=4096 MAX_STEPS=2
export BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=2 LEARNING_RATE=1e-6
export SAVE_STEPS=1
```

Set `TT_CONFIG` to replace the shared YAML. Its only top-level key is
`engine_config`. The launchers set SP and EP explicitly (both default to
1), disable MTP and DSpark, and request full-parameter BF16 SFT with
non-reentrant activation checkpointing. Size resources separately for
the 40-layer checkpoint. The examples write checkpoints and a final
export, so reserve space before starting.

| Variable | Runtime text field | Fresh run |
| --- | --- | --- |
| `DSV41_ENGRAM_HOST_OFFLOAD` | `engram_host_offload` | `true` |
| `DSV41_INDEXER_KL_LOSS_COEFF` | `indexer_kl_loss_coeff` | Model config |

The model applies only explicitly supplied variables in memory. The
launchers supply the fresh-run defaults above. Only frozen tables are supported.
For a model without Engram layers set `DSV41_ENGRAM_HOST_OFFLOAD=false`.

### Text SFT with ms-swift

Use JSONL with a `messages` column, one conversation per line.

```json
{"messages":[{"role":"system","content":"Answer briefly."},{"role":"user","content":"2+2?"},{"role":"assistant","content":"4"}]}
```

```bash
export DATASET=/data/train.jsonl OUTPUT_DIR=/output/v41-swift
bash scripts/runs/deepseek_v41/swift_text_sft.sh --print-command
bash scripts/runs/deepseek_v41/swift_text_sft.sh
```

The [Swift launcher](../../../scripts/runs/deepseek_v41/swift_text_sft.sh)
calls [run_swift.py](../../../scripts/runs/run_swift.py) with
`--model_type turbo_deepseek_v41` and padding-free packing.

### Text SFT with LLaMA-Factory

Register the same JSONL as `v41_chat` in `DATASET_DIR/dataset_info.json`.

```json
{
  "v41_chat": {
    "file_name": "train.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "messages"},
    "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}
  }
}
```

```bash
export DATASET_DIR=/data DATASET=v41_chat OUTPUT_DIR=/output/v41-lf
bash scripts/runs/deepseek_v41/lf_text_sft.sh --print-command
bash scripts/runs/deepseek_v41/lf_text_sft.sh
```

The [LF launcher](../../../scripts/runs/deepseek_v41/lf_text_sft.sh) uses
[run_lf.py](../../../scripts/runs/run_lf.py) with neat packing. Keep
`--pure_bf16 true` so LF full tuning leaves the Engine's parameter dtypes
intact. Otherwise LF 0.9.5 upcasts even the frozen BF16 host table.
The Engine still manages the FP32 head and optimizer. The LF gradient
checkpointing request must match the Engine configuration.

### Checkpoint and resume

Keep `MODEL` pointing to the source HF checkpoint. To resume, set
`RESUME_FROM_CHECKPOINT` to a complete native Trainer checkpoint such as
`/output/v41-swift/checkpoint-1` and run the **same** launcher with
`MAX_STEPS` set to the total target. The launcher reads the saved Host
layout and KL coefficient before model construction. Trainable table
checkpoints and conflicting host settings fail before launch. An explicit
KL coefficient overrides the saved value. Unset the resume variable for a new run.

Periodic saves include model and optimizer DCP plus scheduler state. The
example exports HF weights at the final Swift checkpoint under
`checkpoint-<step>/huggingface/`, or under `OUTPUT_DIR/huggingface/` for
LF. LF's `save_strategy=no` suppresses periodic saves only. The historical
six-layer no-export trial skipped the final export separately.

### Output Head and Loss

Use the existing BF16 backbone policy and FSDP2 world-mesh sharding for
the FP32 output head. The head uses the original FP32 weights and FP32
inputs for both regular CE and chunked CE. Gradients and AdamW moments
remain FP32 and sharded. The final RMSNorm has a separate FSDP unit and
retains its default mixed-precision policy.

Use `--tt_enable_chunk_loss true` to select chunked CE. Qualify regular
and chunked CE separately when changing the sequence length,
parallel topology, or Ascend environment.

### CSA2 Compressor Selection

For supported BF16 packed inputs, AUTO prefers the built-in CANN provider
by default. `csa2_compressor` in `DeepSeek V4.1 NPU fusions` indicates
that the fused path is enabled. Plugins and overrides can select a different
provider. For a CANN run, also check that the dispatcher's `compressor` row
lists `cann_compressor` under `Implementation`. Use a packed sample with at
least one complete compression block to exercise the kernel. An empty
block set takes the Torch fallback.

Under BF16 FSDP2, both routes receive the same BF16 projection weights
from the forward pass. The Torch Compressor converts
those weights and activations to FP32 for its projection and pooling.
AdamW continues to update the sharded FP32 parameters.

Historical six-layer replays (production tree shared by `ac97437` and `afb2b6e`) with identical effective BF16 weights, inputs,
and upstream gradients passed the 1% relative L2 limit against independent
Torch in six initial-weight and six controlled AdamW-update cases. The
maximum post-update error was 0.2880%. The `70f2416` repository operator tests
measured a maximum of 0.2861% in four CANN kernel cases. Earlier replays
with unrounded Native FP32 weights exceeded 1%. Long-run SFT convergence
remains unverified.

To use the Torch Compressor with the other AUTO-selected fusions, set
the following on every node before running the same command.

```bash
export TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR=1
```

Keep Indexer KL and the parallel configuration unchanged for a Compressor
comparison. This fallback can still use fused RMSNorm. The independent
Torch precision reference uses ordinary Torch operations for both
compression and normalization.

`--tt_op_policy native` skips the DSV4.1 fused plan. Use SP1 and
`text_config.indexer_kl_loss_coeff: 0` in that mode. DSV4.1 resolves its
model-local fusions only under AUTO, so CUSTOM also skips that plan.
Under AUTO, the dispatcher selects eligible providers by priority or
`ops.overrides`. The model uses the same RMSNorm provider after CSA2 pooling
and in the decoder. If RMSNorm resolves to Native, the model keeps its
native RMSNorm and Compressor to preserve the BF16 output boundary.
Shape checks, the Compressor disable flag and cross-rank agreement still
apply to external providers.

### Indexer KL and Full-Checkpoint Verification

Set a positive `text_config.indexer_kl_loss_coeff` only with the packed
sparse attention and Lightning Indexer fusions enabled. The CANN
`sparse_lightning_indexer_kl_loss_grad` and
`sparse_lightning_indexer_kl_loss_grad_metadata` entry points are required.
The startup check reports a missing dependency to all ranks.

Local pytest checks cover the Indexer KL math and startup failure propagation
with CPU/Gloo. The separate four-rank Engine/LLaMA-Factory driver,
`test_indexer_kl_engine.py`, requires NPU/HCCL and remains to be run on this
candidate.

## Validation scope

Before the node-shared table migration, both launchers were exercised on
a synthetic three-layer CPU/Gloo fixture with frozen Host Engram. Each
finished two updates and resumed from step one with identical final
model and optimizer tensors, scheduler
state and HF exports within that framework. The checkpoint tokenizer and
reference chat encoder were checked separately on one- and two-turn
examples with and without a system message. These checks do not establish
cross-framework training equivalence or NPU performance.

Historical runs on `043b61d` include 40-layer 64K SFT with SP16/EP64 on
256 NPUs. The reorganized code and new launchers still need their own NPU
validation.

## Implementation map

Model files are in [deepseek_v41](../../../src/torchturbo/models/deepseek_v41).
NPU providers are in [ops/providers/npu](../../../src/torchturbo/ops/providers/npu).

| Commit | Responsibility | Entry points |
| --- | --- | --- |
| M01 | Native model, HF conversion, standard FSDP2 and EP | `modeling_deepseek_v41.py`, `model.py`, `parallel_plan.py`, `mfu.py` |
| M02–M03 | RMSNorm, SwiGLU and mHC | `npu.py` selection, `mhc_pre_sinkhorn_premix.py`, `mhc_post.py` |
| M04–M05 | CANN CSA2, sparse MLA and Lightning Indexer | `npu.py` packing, `cann_compressor.py`, `sparse_flash_mla.py`, `lightning_indexer_v2.py`, `sparse_lightning_indexer.py` |
| M06 | Packed and SP training | `packed_metadata.py`, `install_sequence_parallel()` |
| M07 | Indexer KL | `model.py` startup, `modeling_deepseek_v41.py` target, `sparse_lightning_indexer_kl_loss_grad.py` backward |
| M08 | Frozen node-shared Host Engram | `engram.py`, `model.py` |
| M10–M11 | Swift and LF | `swift_template.py`, `lf_template.py`, [launchers](../../../scripts/runs/deepseek_v41) |
| M12 | Training and validation guide | This document |
