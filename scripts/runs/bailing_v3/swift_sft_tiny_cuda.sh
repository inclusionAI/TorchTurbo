#!/bin/bash
# Ling-3.0-tiny (Bailing-MoE-V3) CUDA end-to-end full-parameter BF16 SFT with TorchTurbo via ms-swift.
#
# Usage:
#   MODEL=/path/to/Ling-3.0-tiny \
#   DATASET=/path/to/AM-Thinking-v1-Distilled/science.jsonl \
#   OUTPUT_DIR=/path/to/output \
#   bash scripts/runs/bailing_v3/swift_sft_tiny_cuda.sh

set -o pipefail
set -eux

MODEL=${MODEL:-/models/Ling-3.0-tiny}
OUTPUT_DIR=${OUTPUT_DIR:-/tmp/torchturbo-sft/$(basename "$MODEL")}
SEQ_LEN=${SEQ_LEN:-2048}
FINETUNING_TYPE=${FINETUNING_TYPE:-full}
DATASET=${DATASET:-/datasets/AM-Thinking-v1-Distilled/science.jsonl}
TT_CONFIG=${TT_CONFIG:-"$(dirname "$0")/sft_tiny_cuda.yaml"}

MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GRAD_ACCUM=${GRAD_ACCUM:-1}
MAX_STEPS=${MAX_STEPS:-100}
SAVE_STEPS=${SAVE_STEPS:-100}
SEED=${SEED:-42}
DATA_SEED=${DATA_SEED:-42}
DATASET_NUM_PROC=${DATASET_NUM_PROC:-16}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

# CUDA / NCCL runtime settings (replaces Ascend NPU / HCCL setup)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=True
export TRANSFORMERS_VERBOSITY=error

export NNODES=${NNODES:-1}
export NODE_RANK=${RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-23556}
export GPUS_PER_NODE=${GPUS_PER_NODE:-2}
export NPROC_PER_NODE=${NPROC_PER_NODE:-${GPUS_PER_NODE}}
export WORLD_SIZE=$((${NPROC_PER_NODE} * ${NNODES}))

CUR_TIME=$(date "+%Y%m%d-%H%M%S")
LOG_FILE=${LOG_FILE_PREFIX:-$OUTPUT_DIR/rank$NODE_RANK}-$CUR_TIME.log
PYTHON=${PYTHON:-python3}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
RUN_SWIFT="${RUN_SWIFT:-${REPO_ROOT}/scripts/runs/run_swift.py}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

DISTRIBUTED_ARGS="
    --nproc_per_node ${NPROC_PER_NODE} \
    --nnodes ${NNODES} \
    --node_rank ${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT}
"

RESUME_ARGS=()
if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
    RESUME_ARGS+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}" --resume_only_model false)
fi

mkdir -p "$OUTPUT_DIR"
echo "$CUR_TIME" > "$LOG_FILE"
echo "$OUTPUT_DIR" >> "$LOG_FILE"

"${PYTHON}" -m torch.distributed.run $DISTRIBUTED_ARGS "${RUN_SWIFT}" \
    --tt_config "${TT_CONFIG}" \
    --model_type turbo_bailing_hybrid \
    --model "${MODEL}" \
    --check_model false \
    --template ling_v3 \
    --add_non_thinking_prefix true \
    --loss_scale ignore_empty_think \
    --dataset "${DATASET}" \
    --load_from_cache_file true \
    --max_length "${SEQ_LEN}" \
    --packing true \
    --packing_length "${SEQ_LEN}" \
    --attn_impl flash_attn \
    --dataset_num_proc "${DATASET_NUM_PROC}" \
    --tuner_type "${FINETUNING_TYPE}" \
    --num_train_epochs 1 \
    --max_steps "${MAX_STEPS}" \
    --per_device_train_batch_size "${MICRO_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --eval_strategy no \
    --weight_decay 0.1 \
    --adam_beta2 0.95 \
    --learning_rate 1e-5 \
    --lr_scheduler_type cosine_with_min_lr \
    --lr_scheduler_kwargs '{"min_lr":1e-7}' \
    --warmup_ratio 0.05 \
    --seed "${SEED}" \
    --data_seed "${DATA_SEED}" \
    --logging_steps 1 \
    --save_strategy steps \
    --save_steps "${SAVE_STEPS}" \
    --save_total_limit 2 \
    --bf16 true \
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS}" \
    --report_to tensorboard \
    --output_dir "${OUTPUT_DIR}" \
    --ddp_timeout 1800000 \
    "${RESUME_ARGS[@]}" \
    ${EXTRA_ARGS} \
    2>&1 | tee -a "$LOG_FILE"
