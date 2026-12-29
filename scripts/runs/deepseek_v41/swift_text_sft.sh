#!/usr/bin/env bash
# Set MODEL, DATASET (JSONL) and OUTPUT_DIR. Use --print-command for a dry run.
set -euo pipefail
source "$(dirname "$0")/text_sft_common.sh"

launch_sft "$HERE/../run_swift.py" sft \
    --model "$MODEL" --model_type turbo_deepseek_v41 --template deepseek_v41 \
    --dataset "$DATASET" --split_dataset_ratio 0 --enable_thinking false \
    --packing true --padding_free true --attn_impl flash_attention_2 \
    --packing_length "$SEQ_LEN" --max_length "$((SEQ_LEN - 1))" \
    --tuner_type full --add_version false --resume_only_model false
