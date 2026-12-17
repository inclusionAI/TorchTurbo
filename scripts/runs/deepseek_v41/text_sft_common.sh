#!/usr/bin/env bash
# Shared TorchTurbo settings for the DeepSeek V4.1 text SFT launchers.
set -euo pipefail

if (( $# > 1 )) || [[ -n ${1:-} && $1 != --print-command ]]; then
    echo "Usage: $0 [--print-command]" >&2
    exit 2
fi
PREVIEW=${1:-}
: "${MODEL:?Set MODEL to a DeepSeek V4.1 checkpoint}"
: "${DATASET:?Set DATASET to the framework dataset}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR for this run}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$HERE/../../../src${PYTHONPATH:+:$PYTHONPATH}"
SEQ_LEN=${SEQ_LEN:-4096}
NNODES=${NNODES:-1}
if (( NNODES > 1 )); then
    : "${NODE_RANK:?Set the node index for multi-node training}"
    : "${MASTER_ADDR:?Set the address of node zero}"
fi

DISTRIBUTED_ARGS=(
    --nnodes "$NNODES" --node_rank "${NODE_RANK:-0}"
    --nproc_per_node "${NPUS_PER_NODE:-1}"
    --master_addr "${MASTER_ADDR:-127.0.0.1}" --master_port "${MASTER_PORT:-29500}"
)
SFT_ARGS=(
    --tt_config "${TT_CONFIG:-$HERE/engine_sft.yaml}"
    --tt_enable_mtp false --tt_enable_dspark false
    --tt_sp_size "${SP_SIZE:-1}" --tt_ep_size "${EP_SIZE:-1}"
    --bf16 true --max_steps "${MAX_STEPS:-2}"
    --per_device_train_batch_size "${BATCH_SIZE:-1}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
    --learning_rate "${LEARNING_RATE:-1e-6}"
    --logging_steps 1 --eval_strategy no --report_to none
    --save_strategy steps --save_steps "${SAVE_STEPS:-100}" --output_dir "$OUTPUT_DIR"
)

if [[ -n ${RESUME_FROM_CHECKPOINT:-} ]]; then
    # Both Trainers build from MODEL before restoring native optimizer state.
    saved=$(python - "$RESUME_FROM_CHECKPOINT" <<'PY'
import os
import sys
from torchturbo.engine.args import string_to_bool
from torchturbo.engine.checkpoint.metadata import load_metadata

metadata = load_metadata(sys.argv[1])
if metadata is None:
    raise SystemExit("Expected a native TorchTurbo checkpoint with model metadata.")
text = metadata["model_config"]["text_config"]
for field in ("engram_host_offload", "train_engram"):
    key = "DSV41_" + field.upper()
    if key in os.environ and string_to_bool(os.environ[key]) != text[field]:
        raise SystemExit(f"{key} conflicts with the checkpoint layout.")
print(text["engram_host_offload"], text["train_engram"], text["indexer_kl_loss_coeff"])
PY
    )
    read -r DSV41_ENGRAM_HOST_OFFLOAD DSV41_TRAIN_ENGRAM saved_kl <<< "${saved##*$'\n'}"
    export DSV41_INDEXER_KL_LOSS_COEFF=${DSV41_INDEXER_KL_LOSS_COEFF:-$saved_kl}
    SFT_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
else
    DSV41_ENGRAM_HOST_OFFLOAD=${DSV41_ENGRAM_HOST_OFFLOAD:-true}
    DSV41_TRAIN_ENGRAM=${DSV41_TRAIN_ENGRAM:-false}
fi
export DSV41_ENGRAM_HOST_OFFLOAD DSV41_TRAIN_ENGRAM

launch_sft() {
    local cmd=(python -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" "$@" "${SFT_ARGS[@]}")
    printf 'DSV41_ENGRAM_HOST_OFFLOAD=%q DSV41_TRAIN_ENGRAM=%q ' "$DSV41_ENGRAM_HOST_OFFLOAD" "$DSV41_TRAIN_ENGRAM"
    if [[ -n ${DSV41_INDEXER_KL_LOSS_COEFF:-} ]]; then
        printf 'DSV41_INDEXER_KL_LOSS_COEFF=%q ' "$DSV41_INDEXER_KL_LOSS_COEFF"
    fi
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ $PREVIEW != --print-command ]]; then
        exec "${cmd[@]}"
    fi
}
