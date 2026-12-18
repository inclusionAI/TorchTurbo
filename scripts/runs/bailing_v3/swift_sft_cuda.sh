#!/usr/bin/env bash
# Ling-3.0-tiny (Bailing-MoE-V3) CUDA BF16 full-parameter SFT with TorchTurbo via ms-swift.
#
# Override MODEL, DATASET, OUTPUT_DIR, GPUS_PER_NODE, SEQ_LEN, TT_CONFIG,
# MAX_STEPS, SAVE_STEPS, RESUME_FROM_CHECKPOINT, PROBE_FILE, or PROBE_OVERWRITE
# via environment variables. Extra CLI flags passed to this script are forwarded
# directly to the launcher.

set -eo pipefail

unset CDPATH
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd -P)"
RUN_SWIFT="${REPO_ROOT}/scripts/runs/run_swift.py"
PROBE_SCRIPT="${SCRIPT_DIR}/measure_cuda_baseline.py"

# Model, dataset, and output configuration.
MODEL=${MODEL:-/models/Ling-3.0-tiny}
DATASET=${DATASET:-/datasets/AM-Thinking-v1-Distilled/science.jsonl}
TT_CONFIG=${TT_CONFIG:-"${SCRIPT_DIR}/sft_cuda.yaml"}
PYTHON=${PYTHON:-python3}

# GPUS_PER_NODE is the source of truth for the local worker count.
# Default only unset counts so explicitly empty values fail validation.
export NNODES=${NNODES-1}
export GPUS_PER_NODE=${GPUS_PER_NODE-2}

# Validate decimal inputs before using them in Bash arithmetic.
if [[ ! "${GPUS_PER_NODE}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'GPUS_PER_NODE must be a positive integer without leading zeros, got: %s\n' "${GPUS_PER_NODE}" >&2
    exit 2
fi

if [[ ! "${NNODES}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'NNODES must be a positive integer without leading zeros, got: %s\n' "${NNODES}" >&2
    exit 2
fi

if [[ "${NNODES}" != "1" && ( -z "${NODE_RANK:-}" || -z "${MASTER_ADDR:-}" ) ]]; then
    printf 'Multi-node training (NNODES=%s) requires explicit, non-empty NODE_RANK and MASTER_ADDR.\n' "${NNODES}" >&2
    exit 2
fi

export NODE_RANK=${NODE_RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}

if [[ ! "${NODE_RANK}" =~ ^(0|[1-9][0-9]*)$ ]]; then
    printf 'NODE_RANK must be a non-negative integer without leading zeros, got: %s\n' "${NODE_RANK}" >&2
    exit 2
fi

if ! (( NODE_RANK < NNODES )); then
    printf 'NODE_RANK (%s) must be less than NNODES (%s).\n' "${NODE_RANK}" "${NNODES}" >&2
    exit 2
fi

export NPROC_PER_NODE="${GPUS_PER_NODE}"
export WORLD_SIZE=$((NPROC_PER_NODE * NNODES))
export MASTER_PORT=${MASTER_PORT:-23556}

# Training configuration.
SEQ_LEN=${SEQ_LEN:-2048}
FINETUNING_TYPE=${FINETUNING_TYPE:-full}
PACKING=${PACKING:-true}
PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
LEARNING_RATE=${LEARNING_RATE:-1e-5}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-cosine_with_min_lr}
LR_SCHEDULER_KWARGS=${LR_SCHEDULER_KWARGS:-'{"min_lr":1e-7}'}
WARMUP_RATIO=${WARMUP_RATIO:-0.05}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.1}
ADAM_BETA2=${ADAM_BETA2:-0.95}
NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
MAX_STEPS=${MAX_STEPS:-100}
SAVE_STEPS=${SAVE_STEPS:-50}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-2}
LOGGING_STEPS=${LOGGING_STEPS:-1}
SEED=${SEED:-42}
DATA_SEED=${DATA_SEED:-${SEED}}
DATASET_NUM_PROC=${DATASET_NUM_PROC:-16}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
SPLIT_DATASET_RATIO=${SPLIT_DATASET_RATIO:-0}
ADD_VERSION=${ADD_VERSION:-false}
REPORT_TO=${REPORT_TO:-tensorboard}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}

# Transformers TrainingArguments.ddp_timeout is measured in seconds.
DDP_TIMEOUT=${DDP_TIMEOUT:-3600}

# An empty PROBE_FILE runs standard training via scripts/runs/run_swift.py.
PROBE_FILE=${PROBE_FILE:-}
PROBE_OVERWRITE=${PROBE_OVERWRITE:-false}

case "${PACKING}" in
    true|false)
        ;;
    *)
        printf 'PACKING must be true or false, got: %s\n' "${PACKING}" >&2
        exit 2
        ;;
esac

case "${PROBE_OVERWRITE}" in
    true|false)
        ;;
    *)
        printf 'PROBE_OVERWRITE must be true or false, got: %s\n' "${PROBE_OVERWRITE}" >&2
        exit 2
        ;;
esac

if [[ ! -f "${RUN_SWIFT}" ]]; then
    printf 'Swift launcher does not exist: %s\n' "${RUN_SWIFT}" >&2
    exit 1
fi

if [[ ! -f "${TT_CONFIG}" ]]; then
    printf 'TorchTurbo configuration does not exist: %s\n' "${TT_CONFIG}" >&2
    exit 1
fi

if [[ -n "${PROBE_FILE}" && ! -f "${PROBE_SCRIPT}" ]]; then
    printf 'CUDA probe launcher does not exist: %s\n' "${PROBE_SCRIPT}" >&2
    exit 1
fi

OUTPUT_DIR=${OUTPUT_DIR:-"${REPO_ROOT}/outputs/bailing_v3/cuda_sft_$(basename -- "${MODEL}")_g${WORLD_SIZE}_seq${SEQ_LEN}"}
CUR_TIME="$(date -u "+%Y%m%dT%H%M%SZ")-node${NODE_RANK}-pid$$"
LOG_FILE="${LOG_FILE_PREFIX:-${OUTPUT_DIR}/rank${NODE_RANK}}-${CUR_TIME}.log"

# Keep CUDA and Python environment identical across normal and probed launches.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export WANDB_DISABLED=${WANDB_DISABLED:-True}
export TRANSFORMERS_VERBOSITY=${TRANSFORMERS_VERBOSITY:-error}
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p -- "${OUTPUT_DIR}" "$(dirname -- "${LOG_FILE}")"
if [[ "${NODE_RANK}" -eq 0 ]]; then
    # Refuse to overwrite an existing snapshot if a name collision occurs.
    (
        set -C
        cat -- "${SCRIPT_DIR}/swift_sft_cuda.sh" > "${OUTPUT_DIR}/swift_sft_cuda-${CUR_TIME}.sh"
        cat -- "${TT_CONFIG}" > "${OUTPUT_DIR}/sft_cuda-${CUR_TIME}.yaml"
    )
fi

{
    echo "start_time=${CUR_TIME}"
    echo "output_dir=${OUTPUT_DIR}"
    echo "model=${MODEL}"
    echo "dataset=${DATASET}"
    echo "tt_config=${TT_CONFIG}"
    echo "world_size=${WORLD_SIZE}"
    echo "seq_len=${SEQ_LEN}"
    echo "max_steps=${MAX_STEPS}"
    echo "save_steps=${SAVE_STEPS}"
    echo "seed=${SEED}"
    echo "data_seed=${DATA_SEED}"
    echo "resume_from_checkpoint=${RESUME_FROM_CHECKPOINT}"
    echo "probe_file=${PROBE_FILE}"
} >> "${LOG_FILE}"

DISTRIBUTED_ARGS=(
    --nproc_per_node "${NPROC_PER_NODE}"
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
)

SWIFT_ARGS=(
    sft
    --tt_config "${TT_CONFIG}"
    --model_type turbo_bailing_hybrid
    --model "${MODEL}"
    --check_model false
    --template ling_v3
    --add_non_thinking_prefix true
    --loss_scale ignore_empty_think
    --dataset "${DATASET}"
    --load_from_cache_file true
    --split_dataset_ratio "${SPLIT_DATASET_RATIO}"
    --max_length "${SEQ_LEN}"
    --packing "${PACKING}"
    --attn_impl flash_attention_2
    --dataset_num_proc "${DATASET_NUM_PROC}"
    --tuner_type "${FINETUNING_TYPE}"
    --num_train_epochs "${NUM_TRAIN_EPOCHS}"
    --max_steps "${MAX_STEPS}"
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
    --eval_strategy no
    --weight_decay "${WEIGHT_DECAY}"
    --adam_beta2 "${ADAM_BETA2}"
    --learning_rate "${LEARNING_RATE}"
    --lr_scheduler_type "${LR_SCHEDULER_TYPE}"
    --lr_scheduler_kwargs "${LR_SCHEDULER_KWARGS}"
    --warmup_ratio "${WARMUP_RATIO}"
    --seed "${SEED}"
    --data_seed "${DATA_SEED}"
    --logging_steps "${LOGGING_STEPS}"
    --save_strategy steps
    --save_steps "${SAVE_STEPS}"
    --save_only_model false
    --save_total_limit "${SAVE_TOTAL_LIMIT}"
    --bf16 true
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
    --report_to "${REPORT_TO}"
    --add_version "${ADD_VERSION}"
    --output_dir "${OUTPUT_DIR}"
    --ddp_timeout "${DDP_TIMEOUT}"
)

if [[ "${PACKING}" == "true" ]]; then
    SWIFT_ARGS+=(--packing_length "${SEQ_LEN}")
fi

if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
    SWIFT_ARGS+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi

if [[ -n "${PROBE_FILE}" ]]; then
    ENTRYPOINT=(
        "${PROBE_SCRIPT}"
        run
        --probe-file "${PROBE_FILE}"
    )
    if [[ "${PROBE_OVERWRITE}" == "true" ]]; then
        ENTRYPOINT+=(--overwrite)
    fi
    ENTRYPOINT+=(--)
else
    ENTRYPOINT=("${RUN_SWIFT}")
fi

"${PYTHON}" -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" \
    "${ENTRYPOINT[@]}" "${SWIFT_ARGS[@]}" "$@" \
    2>&1 | tee -a -- "${LOG_FILE}"
