#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
mkdir -p results/build
build() {
  local dir="$1"
  if [[ "$dir" == step04_vector256 ]];then
    "$CUDACXX_12_9" -std=c++17 -O3 -lineinfo -arch=sm_100a -shared -Xcompiler=-fPIC -Xptxas=-v "$dir/kernel.cu" -o "$dir/libsilu.so" 2>"results/build/$dir.log"
  else
    "$NVCC" -std=c++17 -O3 -lineinfo -arch=sm_89 -shared -Xcompiler=-fPIC -Xptxas=-v "$dir/kernel.cu" -o "$dir/libsilu.so" 2>"results/build/$dir.log"
  fi
  echo "BUILT $dir"
}
if [[ "${1:-all}" == all ]];then
  for dir in step*/;do [[ -f "$dir/kernel.cu" ]]&&build "${dir%/}";done
else build "${1%/}";fi
