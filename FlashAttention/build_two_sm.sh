#!/usr/bin/env bash
# 构建普通 attention 打包库及 Blackwell 原生双 SM 运行程序和动态库。
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
RESULTS="$(cd .. && pwd)/tests/FlashAttention/results"
mkdir -p "$RESULTS/build"
python prepare_two_sm.py
"$NVCC" -std=c++17 -O2 -lineinfo -arch=sm_89 -shared -Xcompiler=-fPIC step7d_native_two_sm/regular_pack.cu -o step7d_native_two_sm/packing-sm89.so
"$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch=sm_100a --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I/usr/local/cuda-12.8/include -Ivendor/cutlass-examples/77_blackwell_fmha -I"$CUTLASS_PATH/examples/common" -L/usr/local/cuda-12.8/lib64/stubs step7d_native_two_sm/runner.cu -lcuda -o step7d_native_two_sm/runner 2>"$RESULTS/build/step7d_native_two_sm.log"
echo 'ARCH_BUILT step7d_native_two_sm sm_100a'
"$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch=sm_100a --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I/usr/local/cuda-12.8/include -Ivendor/cutlass-examples/77_blackwell_fmha -I"$CUTLASS_PATH/examples/common" -L/usr/local/cuda-12.8/lib64/stubs -shared -Xcompiler=-fPIC step7d_native_two_sm/regular.cu -lcuda -o step7d_native_two_sm/regular-sm100a.so 2>"$RESULTS/build/step7d_regular-sm100a.log"
echo 'ARCH_BUILT step7d_regular_mha sm_100a'
