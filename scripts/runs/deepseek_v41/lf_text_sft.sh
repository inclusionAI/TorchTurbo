#!/usr/bin/env bash
# DATASET names an entry in DATASET_DIR/dataset_info.json.
set -euo pipefail
source "$(dirname "$0")/text_sft_common.sh"

# LF otherwise picks the latest checkpoint after the launcher's resume checks.
if [[ -z ${RESUME_FROM_CHECKPOINT:-} ]]; then
    python - "$OUTPUT_DIR" <<'PY'
import os
import sys

output = os.path.expanduser(sys.argv[1])
if os.path.isdir(output):
    from transformers.trainer_utils import get_last_checkpoint

    checkpoint = get_last_checkpoint(output)
    if checkpoint is not None:
        raise SystemExit(f"LLaMA-Factory would resume from {checkpoint}. "
                         "Set RESUME_FROM_CHECKPOINT explicitly or choose a new OUTPUT_DIR.")
PY
fi

# LF full tuning otherwise upcasts even the frozen BF16 host table.
launch_sft "$HERE/../run_lf.py" \
    --stage sft --do_train true --finetuning_type full --gradient_checkpointing true \
    --pure_bf16 true --model_name_or_path "$MODEL" --template deepseek_v41 --enable_thinking false \
    --dataset_dir "${DATASET_DIR:?Set DATASET_DIR}" --dataset "$DATASET" \
    --neat_packing true --cutoff_len "$SEQ_LEN" --flash_attn fa2
