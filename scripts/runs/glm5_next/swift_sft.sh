#!/bin/bash
# GLM-5.3-Flash SFT with TorchTurbo and ms-swift.
#
# Usage:
#   bash scripts/runs/glm5_next/install_swift_deps.sh
#   MODEL=your-model-id bash scripts/runs/glm5_next/swift_sft.sh

set -eo pipefail
set -eux

source "${ASCEND_TOOLKIT_ENV:-/usr/local/Ascend/cann/set_env.sh}"
# model name or path
MODEL=${MODEL:-/models/GLM5-3-Flash}
# output directory
OUTPUT_DIR=${OUTPUT_DIR:-/tmp/tbswift-sft/$(basename "$MODEL")}
# sequence length
SEQ_LEN=${SEQ_LEN:-65536}
# finetuning type
FINETUNING_TYPE=${FINETUNING_TYPE:-full}
# training dataset (must be registered in ${DATASET_DIR}/dataset_info.json)
DATASET=${DATASET:-/datasets/AM-Thinking-v1-Distilled/science.jsonl}
# Use glm5_next for image/video datasets too.
TEMPLATE=${TEMPLATE:-glm5_next}
# Turbo engine flags live in the sibling YAML.
TT_CONFIG=${TT_CONFIG:-"$(dirname "$0")/swift_sft.yaml"}

export HCCL_CONNECT_TIMEOUT=7200
export HCCL_EXEC_TIMEOUT=7200
export HCCL_EVENT_TIMEOUT=14500
export ACL_DEVICE_SYNC_TIMEOUT=14400
export HCCL_OP_EXPANSION_MODE=AI_CPU
export ASCEND_GLOBAL_LOG_LEVEL=3
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_ASYNC_ERROR_HANDLING=0
export HCCL_IF_BASE_PORT=29972
export GLOO_SOCKET_IFNAME=eth0
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=2
export CPU_AFFINITY_CONF=2

export WANDB_DISABLED=True
export ALLOW_EXTRA_ARGS=True
export TRANSFORMERS_VERBOSITY=error
export NNODES=${NNODES:-1}
export NPUS_PER_NODE=${NPUS_PER_NODE:-16}
export NODE_RANK=${RANK:-0}
export WORLD_SIZE=$(($NPUS_PER_NODE * $NNODES))
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-23556}
export ASCEND_PROCESS_LOG_PATH=$OUTPUT_DIR/log

CUR_TIME=$(date "+%Y%m%d-%H%M%S")
LOG_FILE=${LOG_FILE_PREFIX:-$OUTPUT_DIR/rank$NODE_RANK}-$CUR_TIME.log
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
RUN_SWIFT="$REPO_ROOT/scripts/runs/run_swift.py"
SWIFT_SRC_DIR="${SWIFT_SRC_DIR:-/code/ms-swift}"
export PYTHONPATH="${REPO_ROOT}/src:${SWIFT_SRC_DIR}:${PYTHONPATH:-}"

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    --node_rank $NODE_RANK
"

mkdir -p $OUTPUT_DIR
echo $CUR_TIME >> $LOG_FILE
echo $OUTPUT_DIR >> $LOG_FILE

torchrun $DISTRIBUTED_ARGS "$RUN_SWIFT" sft \
    --tt_config "$TT_CONFIG" \
    --model "$MODEL" \
    --model_type turbo_glm5_next \
    --template "$TEMPLATE" \
    --check_model false \
    --attn_impl flash_attn \
    --dataset "$DATASET" \
    --dataset_shuffle false \
    --add_non_thinking_prefix true \
    --loss_scale ignore_empty_think \
    --train_dataloader_shuffle false \
    --split_dataset_ratio 0 \
    --dataset_num_proc 16 \
    --load_from_cache_file false \
    --max_length "$SEQ_LEN" \
    --truncation_strategy delete \
    --packing true \
    --packing_length "$SEQ_LEN" \
    --packing_num_proc 16 \
    --padding_free true \
    --tuner_type "$FINETUNING_TYPE" \
    --bf16 true \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --average_tokens_across_devices true \
    --learning_rate 1.25e-5 \
    --adam_beta2 0.999 \
    --weight_decay 0.0 \
    --lr_scheduler_type cosine \
    --warmup_steps 0 \
    --logging_steps 1 \
    --eval_strategy no \
    --save_strategy "steps" \
    --save_steps 200000000 \
    --save_total_limit 1 \
    --add_version false \
    --report_to tensorboard \
    --seed 42 \
    --ddp_timeout 1800000000 \
    --output_dir "$OUTPUT_DIR" \
    "$@" 2>&1 | tee -a "$LOG_FILE"
