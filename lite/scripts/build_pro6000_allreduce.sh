#!/usr/bin/env bash
set -euo pipefail
uccl_lite_env=${1:-${UCCL_LITE_RUNTIME_ENV:?supply runtime_env.sh or set UCCL_LITE_RUNTIME_ENV}}
uccl_lite_env=$(realpath -- "$uccl_lite_env")
# Source the existing isolated environment; do not install or alter system tools.
uccl_lite_experiment=$(cd "$(dirname "$uccl_lite_env")" && pwd -P)
source "$uccl_lite_env"
cd "$(dirname "$0")/.."
make -j2 pro6000-ar pro6000-ar-reference CUDA_ARCH=sm_120 \
  MSCCLPP_HOME="$uccl_lite_experiment/deps/mscclpp" \
  NCCL_HOME="$uccl_lite_experiment/env/.venv/lib/python3.12/site-packages/nvidia/nccl"
