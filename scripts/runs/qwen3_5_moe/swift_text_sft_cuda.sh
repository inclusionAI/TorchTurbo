#!/bin/bash
# Qwen3.5-MoE text SFT with TorchTurbo via ms-swift on CUDA
#
# Usage:
#   OUTPUT_DIR=/path/to/output bash scripts/runs/qwen3_5_moe/swift_text_sft_cuda.sh

set -o pipefail
set -eux

# model name or path
MODEL=${MODEL:-/models/Qwen3.5-35B-A3B}
# output directory
OUTPUT_DIR=${OUTPUT_DIR:?Set OUTPUT_DIR to a new run directory}
# sequence length
SEQ_LEN=${SEQ_LEN:-2048}
# tuner type: 'full' | 'lora'
FINETUNING_TYPE=${FINETUNING_TYPE:-full}
# training dataset (ms-swift dataset id "repo:subset", or path to a local jsonl/parquet)
DATASET=${DATASET:-/datasets/AM-Thinking-v1-Distilled/science.jsonl}
# turbo engine flags (sp/ep, freeze, cpu offload) live in the sibling yaml.
TT_CONFIG=${TT_CONFIG:-"$(dirname "$0")/swift_text_sft_cuda.yaml"}

export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export WANDB_DISABLED=True
export TRANSFORMERS_VERBOSITY=error
# distributed-launch env (swift's BaseArguments also reads NPROC_PER_NODE /
# RANK / WORLD_SIZE for its own dist setup)
export NNODES=${NNODES:-1}
export NODE_RANK=${RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-23556}
export NPROC_PER_NODE=${NPROC_PER_NODE:-4}
export WORLD_SIZE=$((NPROC_PER_NODE * NNODES))

CUR_TIME=$(date "+%Y%m%d-%H%M%S")
LOG_FILE=${LOG_FILE_PREFIX:-$OUTPUT_DIR/rank$NODE_RANK}-$CUR_TIME.log
# python interpreter (defaults to python3)
PYTHON=${PYTHON:-python3}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
RUN_SWIFT="${REPO_ROOT}/scripts/runs/run_swift.py"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

DISTRIBUTED_ARGS="
    --nproc_per_node ${NPROC_PER_NODE} \
    --nnodes ${NNODES} \
    --node_rank ${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT}
"

mkdir -p "$OUTPUT_DIR"
echo "$CUR_TIME" >> "$LOG_FILE"
echo "$OUTPUT_DIR" >> "$LOG_FILE"

"${PYTHON}" -m torch.distributed.run $DISTRIBUTED_ARGS "${RUN_SWIFT}" \
    --tt_config "${TT_CONFIG}" \
    --model_type turbo_qwen3_5_moe \
    --model "$MODEL" \
    --template qwen3_5 \
    --add_non_thinking_prefix true \
    --loss_scale ignore_empty_think \
    --dataset "$DATASET" \
    --load_from_cache_file true \
    --max_length ${SEQ_LEN} \
    --packing true \
    --packing_length ${SEQ_LEN} \
    --attn_impl flash_attn \
    --dataset_num_proc ${DATASET_NUM_PROC:-32} \
    --tuner_type ${FINETUNING_TYPE} \
    --num_train_epochs 1 \
    --max_steps ${MAX_STEPS:-110} \
    --seed 42 \
    --data_seed 42 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --eval_strategy no \
    --weight_decay 0.1 \
    --adam_beta2 0.95 \
    --learning_rate 1e-5 \
    --lr_scheduler_type cosine_with_min_lr \
    --lr_scheduler_kwargs '{"min_lr":1e-7}' \
    --warmup_ratio 0 \
    --logging_steps 1 \
    --save_strategy ${SAVE_STRATEGY:-steps} \
    --save_steps ${SAVE_STEPS:-100} \
    --save_total_limit 2 \
    --bf16 true \
    --dataloader_num_workers 8 \
    --report_to tensorboard \
    --output_dir "$OUTPUT_DIR" \
    --ddp_timeout 1800 \
    "$@" \
    2>&1 | tee "$LOG_FILE"