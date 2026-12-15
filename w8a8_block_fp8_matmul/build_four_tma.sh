#!/usr/bin/env bash
# 生成四路 TMA 本地源码并交叉编译 Hopper FP8 GEMM 阶段运行程序。
set -euo pipefail
cd "$(dirname "$0")"
RESULTS="$(cd .. && pwd)/tests/w8a8_block_fp8_matmul/results"
mkdir -p "$RESULTS/build"
source /root/cuda_ops/env.sh
python prepare_four_tma.py
"$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch=sm_90a --expt-relaxed-constexpr --expt-extended-lambda -Istep18_hopper_four_tma/override -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I"$CUTLASS_PATH/examples/common" -Ivendor/cutlass-examples/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling -I/usr/local/cuda-12.8/include -L/usr/local/cuda-12.8/lib64/stubs step18_hopper_four_tma/runner.cu -lcuda -o step18_hopper_four_tma/runner 2>"$RESULTS/build/step18_hopper_four_tma.log"
echo 'HOPPER_FOUR_TMA_COMPILED sm_90a'
