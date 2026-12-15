#!/usr/bin/env bash
# 生成并交叉编译 Blackwell TMEM attention 阶段的 SM100a 运行程序。
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
RESULTS="$(cd .. && pwd)/tests/FlashAttention/results"
mkdir -p "$RESULTS/build"
python prepare_blackwell.py
"$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch=sm_100a --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I/usr/local/cuda-12.8/include -Ivendor/cutlass-examples/77_blackwell_fmha -L/usr/local/cuda-12.8/lib64/stubs step7a_blackwell_tmem/runner.cu -lcuda -o step7a_blackwell_tmem/runner 2>"$RESULTS/build/step7a_blackwell_tmem.log"
echo 'ARCH_BUILT step7a_blackwell_tmem sm_100a'
