#!/bin/bash
set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../../.." && pwd)"
source "${script_dir}/../deps/swift_deps.sh"

# Bailing-MoE-V3 (KDA / GLA) requires einops and flash-linear-attention pinned to commit 954438d1
# (matching docker/npu/Dockerfile_aarch64 and docker/cuda/Dockerfile_x86_64).
pip install einops
if ! python3 -c "from fla.modules.convolution import causal_conv1d" >/dev/null 2>&1; then
    tmp_fla="$(mktemp -d)"
    trap 'rm -rf "${tmp_fla}"' EXIT
    git clone https://github.com/fla-org/flash-linear-attention.git "${tmp_fla}/fla"
    git -C "${tmp_fla}/fla" checkout 954438d1
    pip install --no-deps "${tmp_fla}/fla"
    rm -rf "${tmp_fla}"
    trap - EXIT
fi

pip install --no-build-isolation --no-deps -e "${repo_root}"

rm -rf ~/.cache/ ~/.triton/
