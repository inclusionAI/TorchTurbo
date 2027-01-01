#!/bin/bash
# Ling 3.3 Flash BF16 SFT with TorchTurbo via ms-swift.
#
# Set MODEL, DATASET and OUTPUT_DIR before launching on each node.
#   SEQ_LEN=8192 bash scripts/runs/ling3_3_flash/swift_sft.sh [trainer options]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
RUN_SWIFT="${REPO_ROOT}/scripts/runs/run_swift.py"

: "${MODEL:?Set MODEL to the BF16 checkpoint directory}"
: "${DATASET:?Set DATASET to a Swift dataset ID or local path}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a new training output directory}"
TT_CONFIG=${TT_CONFIG:-"${SCRIPT_DIR}/sft.yaml"}
SEQ_LEN=${SEQ_LEN:-8192}
STEPS=${STEPS:-1}
SAVE_STRATEGY=${SAVE_STRATEGY:-steps}
PYTHON=${PYTHON:-python3}

if [[ ! "${SEQ_LEN}" =~ ^[1-9][0-9]*$ ]]; then
    echo "SEQ_LEN must be a positive integer" >&2
    exit 2
fi

export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export NNODES=${NNODES:-1}
export NODE_RANK=${NODE_RANK:-${RANK:-0}}
export NPROC_PER_NODE=${NPROC_PER_NODE:-${NPUS_PER_NODE:-16}}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29671}

DISTRIBUTED_ARGS=(
    --nproc_per_node "${NPROC_PER_NODE}"
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
)

mkdir -p "${OUTPUT_DIR}"
CUR_TIME=$(date "+%Y%m%d-%H%M%S")
LOG_FILE="${LOG_FILE_PREFIX:-${OUTPUT_DIR}/rank${NODE_RANK}}-${CUR_TIME}.log"

"${PYTHON}" -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" "${RUN_SWIFT}" \
    --tt_config "${TT_CONFIG}" \
    --model_type turbo_ling3_3_flash \
    --model "${MODEL}" \
    --check_model false \
    --template bailing_moe_v3_vl \
    --dataset "${DATASET}" \
    --max_length "${SEQ_LEN}" \
    --packing true \
    --packing_length "${SEQ_LEN}" \
    --attn_impl flash_attn \
    --tuner_type full \
    --max_steps "${STEPS}" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --seed 42 \
    --learning_rate 1e-5 \
    --logging_steps 1 \
    --save_strategy "${SAVE_STRATEGY}" \
    --save_steps "${STEPS}" \
    --bf16 true \
    --output_dir "${OUTPUT_DIR}" \
    "$@" 2>&1 | tee "${LOG_FILE}"
