#!/usr/bin/env bash
# ============================================================================
#  build.sh — 编译某个 step（或全部）
#
#  用法:
#     ./build.sh step0_naive_3kernel      # 编译单个
#     ./build.sh all                      # 全部编译
#     ARCH=sm_90 ./build.sh all           # 换目标架构
#
#  产物：<step>/add_rms_norm（可执行文件，留在原地）
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"

NVCC=${NVCC:-/usr/local/cuda-12.6/bin/nvcc}
ARCH=${ARCH:-sm_89}
STD=-std=c++17
OPT=${OPT:--O3}

# sm_90 的 PTX 也一起生成：本机 sm_89 跑不了 TMA 分支，但至少能证明它**编译得过**。
# 没有这一步，"双路径"就只是纸面上的承诺。
GENCODE=(-gencode "arch=compute_${ARCH#sm_},code=sm_${ARCH#sm_}")
if [[ "$ARCH" == "sm_89" ]]; then
  GENCODE+=(-gencode arch=compute_90,code=compute_90)
fi

build_one() {
  local d="$1"
  [[ -f "$d/add_rms_norm.cu" ]] || { echo "跳过 $d（无 add_rms_norm.cu）"; return 0; }
  printf '>>> %-28s ' "$d"
  # -Xptxas -v 打出寄存器/共享内存用量，这是分析 occupancy 的原始数据
  if "$NVCC" $STD $OPT "${GENCODE[@]}" -lineinfo -Xptxas -v \
        "$d/add_rms_norm.cu" -o "$d/add_rms_norm" 2> "/tmp/build_${d}.log"; then
    echo "OK"
  else
    echo "FAILED"
    cat "/tmp/build_${d}.log"
    return 1
  fi
}

if [[ "${1:-}" == "all" ]]; then
  rc=0
  for d in step*/; do
    d=${d%/}
    build_one "$d" || rc=1
  done
  exit $rc
elif [[ -n "${1:-}" ]]; then
  build_one "${1%/}"
else
  echo "用法: $0 <step目录|all>"
  exit 2
fi
