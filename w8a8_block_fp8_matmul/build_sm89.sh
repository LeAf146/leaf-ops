#!/usr/bin/env bash
# Rebuild the SM89 surface, precision and output-fusion stages.
set -euo pipefail
cd "$(dirname "$0")"
source /root/cuda_ops/env.sh
for stage in step00_dequant_bf16 step01_fp8_tensor step02_token_channel step03_block_promotion step04_persistent step05_l2_swizzle step09_async_pipeline step06_quant_precision step07_nvfp4 step08_upstream_fusions step15_fused_rotation step16_fp8_output_bias_stochastic step17_decode_weight_reuse;do
  bash build.sh "$stage"
done
