#!/usr/bin/env bash
# Run only on the required NVIDIA architecture. Every command verifies before
# any result can be treated as target-hardware evidence.
set -euo pipefail
TEST_ROOT="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$TEST_ROOT/../../FlashAttention" && pwd)"
cd "$ROOT"
source /root/cuda_ops/env.sh
major=$(python -c 'import torch; print(torch.cuda.get_device_capability()[0])')
if [[ "$major" == 9 ]];then
  for stage in step5a_hopper_tma step5b_hopper_cooperative step5c_hopper_pingpong step6_hopper_fp8;do
    flock -x /tmp/cuda_ops_gpu.lock "./$stage/runner" --b=1 --h=4 --q=256 --k=256 --verify --iterations=20
  done
  flock -x /tmp/cuda_ops_gpu.lock python "$TEST_ROOT/validate_fp8_native.py"
elif [[ "$major" == 10 ]];then
  flock -x /tmp/cuda_ops_gpu.lock ./step7a_blackwell_tmem/runner --b=1 --h=8 --h_k=2 --q=512 --k=512 --causal --verify --iterations=20
  flock -x /tmp/cuda_ops_gpu.lock ./step7e_blackwell_integrated/runner --b=1 --h=8 --h_k=2 --q=512 --k=512 --causal --verify --iterations=20
  flock -x /tmp/cuda_ops_gpu.lock ./step7e_blackwell_integrated/runner --b=2 --h=8 --h_k=2 --varlen --varlen-q=127:257 --varlen-k=129:259 --causal --verify --iterations=20
  flock -x /tmp/cuda_ops_gpu.lock ./step7d_native_two_sm/runner --b=1 --k=1024 --split_kv=1 --verify --iterations=20
  flock -x /tmp/cuda_ops_gpu.lock python "$TEST_ROOT/validate_two_sm.py"
  flock -x /tmp/cuda_ops_gpu.lock python "$TEST_ROOT/validate_backward.py" --stage step8d_cluster_pairkeys
else
  printf '%s\n' "ARCHITECTURE_KERNELS_NOT_EXECUTED: SM90 or SM100 required, current major=$major"
fi
