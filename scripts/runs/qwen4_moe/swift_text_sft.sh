#!/bin/bash
# Qwen4-35B-A3B (model_type=qwen4_moe) SFT with TorchTurbo via ms-swift.
#
# Install dependencies with: bash scripts/runs/qwen4_moe/install_swift_deps.sh
# Use a Swift cached text dataset prepared for the qwen3_5 template.
# The Qwen4-native reasoning and tool-call fields need a separate template.
# Set MODEL, CACHED_DATASET, MASTER_ADDR and NODE_RANK on each node.

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
RUN_SWIFT="${REPO_ROOT}/scripts/runs/run_swift.py"

: "${MODEL:?Set MODEL to your Qwen4-35B-A3B checkpoint}"
: "${CACHED_DATASET:?Set CACHED_DATASET to a Swift cached text dataset}"
TT_CONFIG=${TT_CONFIG:-"${SCRIPT_DIR}/swift_text_sft.yaml"}
PYTHON=${PYTHON:-python3}
SWIFT_SRC_DIR=${SWIFT_SRC_DIR:-}
SEQ_LEN=${SEQ_LEN:-32768}
MAX_STEPS=${MAX_STEPS:-100}
FINETUNING_TYPE=${FINETUNING_TYPE:-full}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}

export NNODES=${NNODES:-4}
if (( NNODES > 1 )); then
    : "${MASTER_ADDR:?Set MASTER_ADDR to the first node address}"
    : "${NODE_RANK:?Set NODE_RANK for this node}"
fi
export NODE_RANK=${NODE_RANK:-${RANK:-0}}
export NPUS_PER_NODE=${NPUS_PER_NODE:-16}
export NPROC_PER_NODE=${NPROC_PER_NODE:-${NPUS_PER_NODE}}
export WORLD_SIZE=$((NPROC_PER_NODE * NNODES))
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-23576}

OUTPUT_DIR=${OUTPUT_DIR:-"${REPO_ROOT}/outputs/qwen4-35b-a3b/swift_text_sft_node${NNODES}_seq${SEQ_LEN}"}
LOG_FILE="${OUTPUT_DIR}/log-${NODE_RANK}.txt"

source "${ASCEND_TOOLKIT_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"

export HCCL_CONNECT_TIMEOUT=7200
export HCCL_EXEC_TIMEOUT=7200
export HCCL_EVENT_TIMEOUT=14500
export ACL_DEVICE_SYNC_TIMEOUT=14400
export ASCEND_GLOBAL_LOG_LEVEL=3
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-29972}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
export MULTI_STREAM_MEMORY_REUSE=1
export WANDB_DISABLED=True
export TRANSFORMERS_VERBOSITY=error
export ASCEND_PROCESS_LOG_PATH="${OUTPUT_DIR}/ascend_log"
export PYTHONPATH="${REPO_ROOT}/src${SWIFT_SRC_DIR:+:${SWIFT_SRC_DIR}}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${OUTPUT_DIR}"
if [ "${NODE_RANK}" -eq 0 ]; then
    cp -f "$0" "${OUTPUT_DIR}/"
    cp -f "${TT_CONFIG}" "${OUTPUT_DIR}/"
fi
{ date "+%Y%m%d-%H%M%S"; echo "${OUTPUT_DIR}"; } >> "${LOG_FILE}"

DISTRIBUTED_ARGS=(
    --nproc_per_node "${NPROC_PER_NODE}"
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
)

SWIFT_ARGS=(
    sft
    --model_type turbo_qwen4_moe
    --model "${MODEL}"
    --template qwen3_5
    --cached_dataset "${CACHED_DATASET}"
    --load_from_cache_file true
    --max_length "${SEQ_LEN}"
    --packing true
    --packing_length "${SEQ_LEN}"
    --padding_free true
    --attn_impl flash_attention_2
    --dataset_num_proc "${DATASET_NUM_PROC:-16}"
    --tuner_type "${FINETUNING_TYPE}"
    --num_train_epochs 1
    --max_steps "${MAX_STEPS}"
    --per_device_train_batch_size 1
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
    --gradient_checkpointing true
    --eval_strategy no
    --weight_decay 0.1
    --adam_beta2 0.95
    --learning_rate "${LEARNING_RATE:-1e-5}"
    --lr_scheduler_type cosine
    --warmup_ratio 0.05
    --logging_steps 1
    --save_strategy steps
    --save_steps "${SAVE_STEPS:-100}"
    --save_total_limit 2
    --bf16 true
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-4}"
    --report_to tensorboard
    --output_dir "${OUTPUT_DIR}"
    --ddp_timeout 1800000000
    --tt_config "${TT_CONFIG}"
    --tt_freeze_vision_tower true
    --tt_freeze_multi_modal_projector true
    --tt_enable_chunk_loss true
    --tt_loss_chunk_size 2048
)

if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
    SWIFT_ARGS+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi

"${PYTHON}" -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" \
    "${RUN_SWIFT}" "${SWIFT_ARGS[@]}" "$@" \
    2>&1 | tee "${LOG_FILE}"
