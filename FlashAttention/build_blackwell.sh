#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
mkdir -p results/build
python prepare_blackwell.py
"$CUDACXX_12_9" -std=c++17 -O2 -lineinfo -arch=sm_100a --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_PATH/include" -I"$CUTLASS_PATH/tools/util/include" -I/usr/local/cuda-12.8/include -Ivendor/cutlass-examples/77_blackwell_fmha -L/usr/local/cuda-12.8/lib64/stubs step7a_blackwell_tmem/runner.cu -lcuda -o step7a_blackwell_tmem/runner 2>results/build/step7a_blackwell_tmem.log
echo 'ARCH_BUILT step7a_blackwell_tmem sm_100a'
