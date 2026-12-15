#!/usr/bin/env bash
# 编译 SiLUAndMul 各 CUDA 阶段动态库，并为 256 位向量阶段选择 SM100a。
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
RESULTS="$(cd .. && pwd)/tests/SiluAndMul/results"
mkdir -p "$RESULTS/build"
build() {
  local dir="$1"
  if [[ "$dir" == step04_vector256 ]];then
    "$CUDACXX_12_9" -std=c++17 -O3 -lineinfo -arch=sm_100a -shared -Xcompiler=-fPIC -Xptxas=-v "$dir/kernel.cu" -o "$dir/libsilu.so" 2>"$RESULTS/build/$dir.log"
  else
    "$NVCC" -std=c++17 -O3 -lineinfo -arch=sm_89 -shared -Xcompiler=-fPIC -Xptxas=-v "$dir/kernel.cu" -o "$dir/libsilu.so" 2>"$RESULTS/build/$dir.log"
  fi
  echo "BUILT $dir"
}
if [[ "${1:-all}" == all ]];then
  for dir in step*/;do [[ -f "$dir/kernel.cu" ]]&&build "${dir%/}";done
else build "${1%/}";fi
