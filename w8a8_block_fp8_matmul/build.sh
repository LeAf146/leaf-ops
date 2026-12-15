#!/usr/bin/env bash
# 将指定 FP8 GEMM 或量化融合阶段编译为 SM89 动态库并设置对应输出名称。
set -euo pipefail
cd "$(dirname "$0")"
RESULTS="$(cd .. && pwd)/tests/w8a8_block_fp8_matmul/results"
mkdir -p "$RESULTS/build"
source /root/cuda_ops/env.sh
export MAX_JOBS=4
step=${1:?step directory required}
mkdir -p "$step/build"
  "${NVCC}" -std=c++17 -O3 -lineinfo -arch=sm_89 -shared -Xcompiler -fPIC -Icommon "$step/kernel.cu" -lcublas -o "$step/build/libgemm.so" 2>"$RESULTS/build/${step}-compile.log"
  if [[ "$step" == step06_quant_precision || "$step" == step07_nvfp4 || "$step" == step08_upstream_fusions || "$step" == step15_fused_rotation || "$step" == step16_fp8_output_bias_stochastic ]];then
    cp "$step/build/libgemm.so" "$step/build/operator.so"
  fi
  echo "BUILT $step"
