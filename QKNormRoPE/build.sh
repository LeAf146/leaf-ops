#!/usr/bin/env bash
# 编译 QKNormRoPE 各阶段动态库，区分 SM89 普通阶段与 SM90a PDL 阶段。
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
export MAX_JOBS=1
RESULTS="$(cd .. && pwd)/tests/QKNormRoPE/results"
mkdir -p "$RESULTS"
build_one(){
  local step="$1"
  if [[ "$step" == step6_sm90_pdl ]];then
    "$CUDACXX_12_9" -std=c++17 -O3 --fmad=false -lineinfo -Xptxas=-v -arch=sm_90a -shared -Xcompiler=-fPIC "$step/operator.cu" -o "$step/operator-sm90a.so" 2>"$RESULTS/build-${step}-sm90a.log"
  else
    local extra=()
    [[ "$step" == step7_variants ]]&&extra+=("$step/cache.cu")
    "$NVCC" -std=c++17 -O3 --fmad=false -lineinfo -Xptxas=-v -arch=sm_89 -shared -Xcompiler=-fPIC "$step/operator.cu" "${extra[@]}" -o "$step/operator.so" 2>"$RESULTS/build-${step}-sm89.log"
  fi
  echo "BUILT $step"
}
if [[ "${1:-all}" == all ]];then for step in step*/;do [[ -f "$step/operator.cu" ]]&&build_one "${step%/}";done
else build_one "${1%/}";fi
