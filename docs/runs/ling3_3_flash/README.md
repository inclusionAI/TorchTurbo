# Ling 3.3 Flash SFT

Both launchers require a BF16 checkpoint with `model_type=ling3_3_flash`. Swift registers it as `turbo_ling3_3_flash`. The shared `bailing_moe_v3_vl` template controls chat formatting and multimodal inputs.

Use a compatible trainer environment with OpenCV, PyAV and the official processor files.

## Prepare the checkpoint

After converting FP8 weights to BF16, set `BF16_DIR` to the conversion output directory. Run this once in the TorchTurbo environment. It validates the checkpoint configuration, updates the model registration in `config.json` and preserves the processor and tokenizer mappings.

```bash
python - "${BF16_DIR:?Set BF16_DIR to the BF16 output directory}/config.json" <<'PYTHON'
import json
import sys
from pathlib import Path

from torchturbo.models.ling3_3_flash.configuration_ling3_3_flash import Ling33FlashConfig

path = Path(sys.argv[1])
config = json.loads(path.read_text())
if not (config.get("text_config") or config.get("llm_config")):
    raise ValueError("Missing text configuration")
Ling33FlashConfig(**config)
config["model_type"] = "ling3_3_flash"
config["architectures"] = ["TurboLing33FlashForConditionalGeneration"]
for key in ("text_config", "llm_config"):
    if config.get(key):
        config[key]["model_type"] = "ling3_3_flash_text"
for key in ("AutoConfig", "AutoModelForCausalLM"):
    (config.get("auto_map") or {}).pop(key, None)
tmp = path.with_suffix(".json.new")
tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
tmp.replace(path)
PYTHON
```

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

The MLA layers train and save the original `w_kc` and `w_vc` parameters. With Muon they use the AdamW parameter group. LoRA `all-linear` leaves both frozen. Adapters targeting the former `kv_b_proj` are incompatible with this layout.

The Indexer is frozen by default. Its discrete selection receives no LM gradient. Training the full Indexer requires selected-block KL and merged HF export with DCP for resume. A standalone adapter omits those weights. Report measured tokens per second separately from the dense-equivalent MFU estimate.
