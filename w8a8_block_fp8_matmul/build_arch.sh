#!/usr/bin/env bash
# 生成并交叉编译 Hopper 与 Blackwell 专用 GEMM 阶段运行程序。
set -euo pipefail
cd "$(dirname "$0")"
RESULTS="$(cd .. && pwd)/tests/w8a8_block_fp8_matmul/results"
mkdir -p "$RESULTS/build"
source /root/cuda_ops/env.sh
python prepare_arch.py
for stage in step10_hopper_tma_wgmma step11_blackwell_groupwise step12_blackwell_mxfp8 step13_blackwell_nvfp4;do
  arch=sm_100a
  [[ "$stage" == step10* ]] && arch=sm_90a
  "$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch="$arch" --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I"$CUTLASS_PATH/examples/common" -Ivendor/cutlass-examples/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling -I/usr/local/cuda-12.8/include -L/usr/local/cuda-12.8/lib64/stubs "$stage/runner.cu" -lcuda -o "$stage/runner" 2>"$RESULTS/build/$stage.log"
  echo "GEMM_ARCH_BUILT $stage $arch"
done
