#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
mkdir -p results/build
python prepare_nvfp4_native.py
"$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch=sm_100a --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I"$CUTLASS_PATH/examples/common" -I/usr/local/cuda-12.8/include -L/usr/local/cuda-12.8/lib64/stubs -shared -Xcompiler=-fPIC step14_nvfp4_twolevel_native/operator.cu -lcuda -o step14_nvfp4_twolevel_native/operator.so 2>results/build/step14_nvfp4_twolevel_native.log
echo 'NVFP4_TWOLEVEL_NATIVE_COMPILED sm_100a'
