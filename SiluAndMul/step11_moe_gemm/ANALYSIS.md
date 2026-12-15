# step11_moe_gemm 优化分析

上一步瓶颈：多专家路由后中间激活落地。

改动与原理：grid.z为专家，按每token专家ID选择对应投影并在CTA内激活。

条件与限制：无效token跳过写入但参与block屏障；尚未sorted专家的通用路由会有冗余block，实际负收益也保存。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step11_moe_gemm
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_gemm.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/benchmark_advanced.py
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## 融合与未融合投影参考链

| M,K,d | 融合ms | 参考链ms | 加速比 |
|---|---|---|---|
| 1,128,128 | 0.008096 | 0.010240 | 1.265x |
| 8,256,128 | 0.012288 | 0.013312 | 1.083x |
| 128,256,256 | 0.020736 | 0.015360 | 0.741x |
