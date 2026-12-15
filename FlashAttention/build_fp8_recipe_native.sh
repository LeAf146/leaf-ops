#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
mkdir -p results/build
[[ -f step6_hopper_fp8/runner.cu ]] || python prepare_arch_runners.py
"$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch=sm_90a --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I/usr/local/cuda-12.8/include -Ivendor/cutlass-examples/88_hopper_fmha -L/usr/local/cuda-12.8/lib64/stubs -shared -Xcompiler=-fPIC step6_hopper_fp8/recipe_native.cu -lcuda -o step6_hopper_fp8/recipe-sm90a.so 2>results/build/step6_recipe-sm90a.log
echo 'ARCH_BUILT fp8_scaled_recipe sm_90a'
