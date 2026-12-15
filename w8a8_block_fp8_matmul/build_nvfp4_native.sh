#!/usr/bin/env bash
# 生成 NVFP4 参考运行源码并交叉编译 Blackwell 两级 NVFP4 GEMM 动态库。
set -euo pipefail
cd "$(dirname "$0")"
RESULTS="$(cd .. && pwd)/tests/w8a8_block_fp8_matmul/results"
mkdir -p "$RESULTS/build"
source /root/cuda_ops/env.sh
python prepare_nvfp4_native.py
"$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch=sm_100a --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I"$CUTLASS_PATH/examples/common" -I/usr/local/cuda-12.8/include -L/usr/local/cuda-12.8/lib64/stubs -shared -Xcompiler=-fPIC step14_nvfp4_twolevel_native/operator.cu -lcuda -o step14_nvfp4_twolevel_native/operator.so 2>"$RESULTS/build/step14_nvfp4_twolevel_native.log"
echo 'NVFP4_TWOLEVEL_NATIVE_COMPILED sm_100a'
