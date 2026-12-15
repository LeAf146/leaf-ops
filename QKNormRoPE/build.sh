#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
export MAX_JOBS=1
mkdir -p results build
build_one(){
  local step="$1"
  if [[ "$step" == step6_sm90_pdl ]];then
    "$CUDACXX_12_9" -std=c++17 -O3 --fmad=false -lineinfo -Xptxas=-v -arch=sm_90a -shared -Xcompiler=-fPIC "$step/operator.cu" -o "$step/operator-sm90a.so" 2>"results/build-${step}-sm90a.log"
  else
    local extra=()
    [[ "$step" == step7_variants ]]&&extra+=("$step/cache.cu")
    "$NVCC" -std=c++17 -O3 --fmad=false -lineinfo -Xptxas=-v -arch=sm_89 -shared -Xcompiler=-fPIC "$step/operator.cu" "${extra[@]}" -o "$step/operator.so" 2>"results/build-${step}-sm89.log"
  fi
  echo "BUILT $step"
}
if [[ "${1:-all}" == all ]];then for step in step*/;do [[ -f "$step/operator.cu" ]]&&build_one "${step%/}";done
else build_one "${1%/}";fi
