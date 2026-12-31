#!/usr/bin/env bash
# Single-node CUDA BF16 full SFT for Ling-3.0-tiny through ms-swift.
set -euo pipefail

dry_run=false
if [[ ${1:-} == --dry-run ]]; then
    dry_run=true
    shift
fi

: "${MODEL:?Set MODEL to the verified Ling-3.0-tiny snapshot}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a directory for this run}"
: "${MFU_CARD:?Set MFU_CARD to the actual GPU name in the TorchTurbo MFU table}"

if [[ -n ${CACHED_DATASET:-} ]]; then
    dataset_args=(--cached_dataset "$CACHED_DATASET")
else
    : "${DATASET:?Set DATASET to the verified science.jsonl file}"
    dataset_args=(--dataset "$DATASET")
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../../.." && pwd)
python=${PYTHON:-python3}
config=${TT_CONFIG:-"$script_dir/sft_cuda.yaml"}
nproc=${NPROC_PER_NODE:-2}
seq_len=${SEQ_LEN:-2048}
steps=${MAX_STEPS:-110}
save_steps=${SAVE_STEPS:-100}
grad_accum=${GRAD_ACCUM:-1}
loss_chunk_size=${LOSS_CHUNK_SIZE:-1024}

case "$seq_len" in
    2048|4096) ;;
    *) echo "SEQ_LEN must be 2048 or 4096" >&2; exit 2 ;;
esac
for value in "$nproc" "$steps" "$save_steps" "$grad_accum" "$loss_chunk_size"; do
    if [[ ! $value =~ ^[1-9][0-9]*$ ]]; then
        echo "Process count, step counts, accumulation and chunk size must be positive integers" >&2
        exit 2
    fi
done

command=(
    "$python" -m torch.distributed.run --standalone --nproc-per-node="$nproc"
    "$repo_root/scripts/runs/run_swift.py" sft
    --tt_config "$config"
    --tt_card_name "$MFU_CARD"
    --tt_loss_chunk_size "$loss_chunk_size"
    --model_type turbo_bailing_hybrid
    --model "$MODEL"
    --check_model false
    --template ling_v3
    --add_non_thinking_prefix true
    --loss_scale ignore_empty_think
    "${dataset_args[@]}"
    --max_length "$seq_len"
    --packing true
    --packing_length "$seq_len"
    --attn_impl flash_attn
    --dataset_num_proc "${DATASET_NUM_PROC:-8}"
    --tuner_type full
    --per_device_train_batch_size 1
    --gradient_accumulation_steps "$grad_accum"
    --max_steps "$steps"
    --eval_strategy no
    --weight_decay 0.1
    --adam_beta2 0.95
    --learning_rate 1e-5
    --lr_scheduler_type cosine_with_min_lr
    --lr_scheduler_kwargs '{"min_lr":1e-7}'
    --warmup_ratio 0.05
    --seed 71
    --data_seed 71
    --logging_steps 1
    --save_strategy steps
    --save_steps "$save_steps"
    --save_total_limit 2
    --save_only_model false
    --bf16 true
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-4}"
    --report_to none
    --output_dir "$OUTPUT_DIR"
)

if [[ -n ${RESUME_FROM_CHECKPOINT:-} ]]; then
    command+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT" --resume_only_model false)
fi
command+=("$@")

if [[ $dry_run == true ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

if [[ ! -f "$MODEL/config.json" || ! -f "$config" ]]; then
    echo "Model config or engine configuration is missing" >&2
    exit 2
fi
if [[ -n ${CACHED_DATASET:-} ]]; then
    if [[ ! -d "$CACHED_DATASET" ]]; then
        echo "Cached dataset directory is missing" >&2
        exit 2
    fi
elif [[ ! -f "$DATASET" ]]; then
    echo "Dataset file is missing" >&2
    exit 2
fi
if [[ -n ${RESUME_FROM_CHECKPOINT:-} && ! -f "$RESUME_FROM_CHECKPOINT/trainer_state.json" ]]; then
    echo "Resume path needs a training checkpoint containing trainer_state.json" >&2
    exit 2
fi

export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${command[@]}"
