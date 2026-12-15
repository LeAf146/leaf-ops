#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
mkdir -p results/build
python prepare_arch.py
for stage in step10_hopper_tma_wgmma step11_blackwell_groupwise step12_blackwell_mxfp8 step13_blackwell_nvfp4;do
  arch=sm_100a
  [[ "$stage" == step10* ]] && arch=sm_90a
  "$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch="$arch" --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I"$CUTLASS_PATH/examples/common" -Ivendor/cutlass-examples/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling -I/usr/local/cuda-12.8/include -L/usr/local/cuda-12.8/lib64/stubs "$stage/runner.cu" -lcuda -o "$stage/runner" 2>"results/build/$stage.log"
  echo "GEMM_ARCH_BUILT $stage $arch"
done
