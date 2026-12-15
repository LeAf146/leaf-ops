#!/usr/bin/env bash
# 按 GPU 架构选择 Hopper 或 Blackwell GEMM 阶段，串行执行目标硬件验证。
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
major=$(python -c 'import torch;print(torch.cuda.get_device_capability()[0])')
if [[ "$major" == 9 ]];then
  flock -x /tmp/cuda_ops_gpu.lock ./step10_hopper_tma_wgmma/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20
  flock -x /tmp/cuda_ops_gpu.lock ./step18_hopper_four_tma/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20
elif [[ "$major" == 10 ]];then
  flock -x /tmp/cuda_ops_gpu.lock ./step11_blackwell_groupwise/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20
  flock -x /tmp/cuda_ops_gpu.lock ./step12_blackwell_mxfp8/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20
  bash build_nvfp4_native.sh
  flock -x /tmp/cuda_ops_gpu.lock ./step13_blackwell_nvfp4/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20
  flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_nvfp4_native.py
else
  printf '%s\n' "ARCHITECTURE_GEMM_NOT_EXECUTED: SM90/100 required; current SM$major"
fi
