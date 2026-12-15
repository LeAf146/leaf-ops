#!/usr/bin/env bash
# 生成并交叉编译整合软件指数与调度优化的 Blackwell attention 运行程序。
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
RESULTS="$(cd .. && pwd)/tests/FlashAttention/results"
mkdir -p "$RESULTS/build"
python prepare_integrated_blackwell.py
"$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch=sm_100a --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I/usr/local/cuda-12.8/include -Ivendor/cutlass-examples/77_blackwell_fmha -L/usr/local/cuda-12.8/lib64/stubs step7e_blackwell_integrated/runner.cu -lcuda -o step7e_blackwell_integrated/runner 2>"$RESULTS/build/step7e_blackwell_integrated.log"
echo 'ARCH_BUILT step7e_blackwell_integrated sm_100a'
