#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
export MAX_JOBS=4
step=${1:?step directory required}
mkdir -p "$step/build"
  "${NVCC}" -std=c++17 -O3 -lineinfo -arch=sm_89 -shared -Xcompiler -fPIC -Icommon "$step/kernel.cu" -lcublas -o "$step/build/libgemm.so" 2>"$step/build/compile.log"
  if [[ "$step" == step06_quant_precision || "$step" == step07_nvfp4 || "$step" == step08_upstream_fusions || "$step" == step15_fused_rotation || "$step" == step16_fp8_output_bias_stochastic ]];then
    cp "$step/build/libgemm.so" "$step/build/operator.so"
  fi
  echo "BUILT $step"
