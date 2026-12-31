# Ling 3.3 Flash SFT

Both launchers use the shared `bailing_moe_v3_vl` chat template. Install OpenCV and PyAV in the trainer environment.

## Prepare the checkpoint

Convert the official weights to BF16 and set `BF16_DIR` to the output directory. Keep the original `model_type`, `architectures`, `auto_map` and the official Python, processor and tokenizer files.

Swift (`turbo_ling3_3_flash`) and LlamaFactory select `ling3_3_flash` in memory. Direct engine callers should pass `resolve_ling_config(config)` from `torchturbo.models.ling3_3_flash.configuration_ling3_3_flash` as `init_kwargs["config"]`.

HF export copies the BF16 checkpoint's configuration and Python files. To load the official model, use `trust_remote_code=True` in a separate Transformers process without TorchTurbo's model registrations.

## Launch training

On each node, point both launchers at the prepared BF16 directory.

```bash
export MODEL="$BF16_DIR"
```

Use a fresh output directory per run. Launch once on each node, setting NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT and NPROC_PER_NODE to match your allocation.

```bash
DATASET="$SWIFT_DATA" OUTPUT_DIR="$SWIFT_OUTPUT" bash scripts/runs/ling3_3_flash/swift_sft.sh
DATASET_DIR="$LF_DATA" DATASET="$LF_NAME" OUTPUT_DIR="$LF_OUTPUT" bash scripts/runs/ling3_3_flash/lf_sft.sh
```

Both scripts use `sft.yaml` by default. Check the parallelism and batch settings against your allocation. Use `TT_CONFIG` to select a different configuration for your cluster.

Set `STEPS` to change the number of optimizer steps (default 1) and `SEQ_LEN` to set the sequence length in tokens (default 8192). Swift uses the same length for `--max_length` and `--packing_length`.

```bash
SEQ_LEN=131072 DATASET="$SWIFT_DATA" OUTPUT_DIR="$SWIFT_OUTPUT" \
  bash scripts/runs/ling3_3_flash/swift_sft.sh
```

Changing the sequence length leaves the parallel plan, optimizer placement and node count unchanged. Check memory capacity before running long sequences.

## Training behavior

The MLA layers train and save the original `w_kc` and `w_vc` parameters. With Muon they use the AdamW parameter group. LoRA `all-linear` leaves both frozen.

The CSA Indexer is frozen by default. To train it with selected-block KL, set `indexer_trainable` to `true` and `dsa_indexer_loss_coeff` to a positive value (e.g. `0.1`) under `text_config` or `llm_config` in the checkpoint's `config.json`. Keep `dsa_global_kl_loss_coeff` at `0.0`.

During Indexer training, `freeze_policy` must leave at least one trainable parameter per Indexer. With LoRA, use merged HF export and DCP for resume.

Report measured tokens per second separately from the dense-equivalent MFU estimate.
