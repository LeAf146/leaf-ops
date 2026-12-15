#!/usr/bin/env bash
# 编译 AddRMSNorm 各阶段动态库，TMA 阶段使用 SM90a，其余阶段默认使用 SM89。
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
RESULTS="$(cd .. && pwd)/tests/AddRMSNorm/results"
mkdir -p "$RESULTS/build"
build_one() {
  local stage="$1"
  [[ -f "$stage/kernel.cu" ]] || { echo "No kernel: $stage" >&2; return 2; }
  if [[ "$stage" == step5_tma_pipeline ]]; then
    "$CUDACXX_12_9" -std=c++17 -O3 -lineinfo -arch=sm_90a -shared -Xcompiler=-fPIC -Xptxas=-v "$stage/kernel.cu" -L/usr/local/cuda-12.8/lib64/stubs -lcuda -o "$stage/librms.so" 2>"$RESULTS/build/${stage}.log"
  else
    "$NVCC" -std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_89}" -shared -Xcompiler=-fPIC -Xptxas=-v "$stage/kernel.cu" -o "$stage/librms.so" 2>"$RESULTS/build/${stage}.log"
  fi
  echo "BUILT $stage"
}
if [[ "${1:-all}" == all ]];then
  for stage in step*/;do [[ -f "$stage/kernel.cu" ]] && build_one "${stage%/}";done
else build_one "${1%/}";fi
