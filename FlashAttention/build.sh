#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
mkdir -p results/build
build_one(){
  local dir="$1"
  if [[ "$dir" == step8d_cluster_pairkeys ]];then
    "$CUDACXX_12_9" -std=c++17 -O3 -lineinfo -arch=sm_100a -shared -Xcompiler=-fPIC -Xptxas=-v "$dir/operator.cu" -o "$dir/operator.so" 2>"results/build/${dir}.log"
  else
    "$NVCC" -std=c++17 -O3 -lineinfo -arch=sm_89 -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" --expt-relaxed-constexpr --expt-extended-lambda -shared -Xcompiler=-fPIC -Xptxas=-v "$dir/operator.cu" -o "$dir/operator.so" 2>"results/build/${dir}.log"
  fi
  echo "BUILT $dir"
}
if [[ "${1:-all}" == all ]];then for dir in step*/;do [[ -f "$dir/operator.cu" ]]&&build_one "${dir%/}";done
else build_one "${1%/}";fi
