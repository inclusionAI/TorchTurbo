#!/usr/bin/env bash
# Run a paired 2048 or 4096 comparison on a reserved single-node GPU allocation.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
metrics="$script_dir/benchmark_cuda_metrics.py"
export NPROC_PER_NODE=${NPROC_PER_NODE:-2}
export SEQ_LEN=${SEQ_LEN:-2048}
export TORCHTURBO_BENCHMARK_WARMUP=20 TORCHTURBO_BENCHMARK_STEPS=50 MAX_STEPS=70
export TT_CONFIG=${TT_CONFIG:-"$script_dir/sft_cuda.yaml"}
export PYTHONPATH="$script_dir/../../../src${PYTHONPATH:+:$PYTHONPATH}"
: "${RESULTS:?Set RESULTS to a fresh output directory}"
: "${MODEL:?Set MODEL to the pinned model directory}"
: "${PEAK_BF16_TFLOPS:?Set the dense BF16 peak per card}"
unset RESUME_FROM_CHECKPOINT
baseline_config=$TT_CONFIG
candidate_config=$TT_CONFIG
candidate_chunk=512
case "${1:-chunk}" in
    chunk) baseline_chunk=1024; baseline_threads=1; candidate_threads=1 ;;
    chunk4) baseline_chunk=1024; baseline_threads=4; candidate_threads=4 ;;
    threads) baseline_chunk=512; baseline_threads=1; candidate_threads=4 ;;
    native256)
        baseline_chunk=1024; candidate_chunk=256
        baseline_threads=4; candidate_threads=4
        candidate_config=${NATIVE_CONFIG:?Set NATIVE_CONFIG to the native prefetch YAML}
        ;;
    *) echo "Usage: $0 [chunk|chunk4|threads|native256]" >&2; exit 2 ;;
esac

mkdir -- "$RESULTS"
for pair in baseline-1 candidate-1 candidate-2 baseline-2 baseline-3 candidate-3; do
    export TT_CONFIG="$baseline_config"
    export LOSS_CHUNK_SIZE="$baseline_chunk" OMP_NUM_THREADS="$baseline_threads" MKL_NUM_THREADS="$baseline_threads"
    if [[ $pair == candidate-* ]]; then
        export TT_CONFIG="$candidate_config"
        export LOSS_CHUNK_SIZE="$candidate_chunk" OMP_NUM_THREADS="$candidate_threads" MKL_NUM_THREADS="$candidate_threads"
    fi
    export OUTPUT_DIR="$RESULTS/$pair/run"
    export TORCHTURBO_BENCHMARK_DIR="$RESULTS/$pair/ranks"
    mkdir -- "$RESULTS/$pair"
    bash "$script_dir/swift_sft_cuda.sh" --add_version false --save_strategy no \
        --tt_log_mfu false --external_plugins "$metrics" --callbacks torchturbo_cuda_benchmark \
        2>&1 | tee "$RESULTS/$pair/trainer.log"
done

"${PYTHON:-python3}" "$metrics" --world-size "$NPROC_PER_NODE" \
    --baseline "$RESULTS"/baseline-*/ranks --candidate "$RESULTS"/candidate-*/ranks \
    --model-config "$MODEL/config.json" --engine-config "$TT_CONFIG" \
    --peak-bf16-tflops "$PEAK_BF16_TFLOPS" | tee "$RESULTS/comparison.json"
