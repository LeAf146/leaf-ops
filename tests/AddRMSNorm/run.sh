#!/usr/bin/env bash
# ============================================================================
#  run.sh — 编译并运行某个 step
#
#  用法:
#     ./run.sh step0_naive_3kernel
#     ./run.sh step0_naive_3kernel --M 1024,8192 --H 4096
#     此入口仅保留历史 step0；新版使用 validation.py。
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -lt 1 ]]; then
  echo "用法: $0 <step目录> [传给 kernel 的参数...]"
  exit 2
fi

D="${1%/}"; shift
[[ -d "legacy/$D" ]] || { echo "没有目录: $D"; exit 2; }

bash ./build.sh "$D" > /dev/null
exec "./legacy/$D/add_rms_norm" "$@"
