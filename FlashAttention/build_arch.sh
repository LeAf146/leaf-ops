#!/usr/bin/env bash
# 生成并交叉编译 Hopper TMA、协作、ping-pong 和 FP8 attention 阶段运行程序。
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
RESULTS="$(cd .. && pwd)/tests/FlashAttention/results"
mkdir -p "$RESULTS/build"
python prepare_arch_runners.py
for stage in step5a_hopper_tma step5b_hopper_cooperative step5c_hopper_pingpong step6_hopper_fp8;do
  "$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch=sm_90a --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I/usr/local/cuda-12.8/include -L/usr/local/cuda-12.8/lib64/stubs "$stage/runner.cu" -lcuda -o "$stage/runner" 2>"$RESULTS/build/$stage.log"
  echo "ARCH_BUILT $stage sm_90a"
done
