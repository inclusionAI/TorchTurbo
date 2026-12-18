#!/usr/bin/env bash
# DATASET names an entry in DATASET_DIR/dataset_info.json.
set -euo pipefail
source "$(dirname "$0")/text_sft_common.sh"

# LF full tuning otherwise upcasts even the frozen BF16 host table.
launch_sft "$HERE/../run_lf.py" \
    --stage sft --do_train true --finetuning_type full --gradient_checkpointing true \
    --pure_bf16 true --model_name_or_path "$MODEL" --template deepseek_v41 --enable_thinking false \
    --dataset_dir "${DATASET_DIR:?Set DATASET_DIR}" --dataset "$DATASET" \
    --neat_packing true --cutoff_len "$SEQ_LEN" --flash_attn fa2
