# step2_block_fused 优化分析

上一步瓶颈：norm写出再读给rope。

实现与变化：一个CTA一个head，shared保留normalized行并执行旋转。

约束与取舍：规约与归一化后各有CTA屏障。普通heads维度64/128/256均实例验证。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh step2_block_fused
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validation.py --stage step2_block_fused
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_variants.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_timings.py
```

状态：已实现、已编译；已在RTX4090运行；编译器对照的数值差异单独记录。

## BF16 Hq32/Hk8/d128实测

| T | 本步ms | 五kernel ms | 加速比 |
|---|---|---|---|
| 1 | 0.004096 | 0.009056 | 2.211x |
| 8 | 0.004096 | 0.009216 | 2.250x |
| 64 | 0.006016 | 0.012960 | 2.154x |
| 128 | 0.008032 | 0.017088 | 2.127x |
| 512 | 0.019104 | 0.040960 | 2.144x |
| 4096 | 0.150272 | 0.317248 | 2.111x |
| 16384 | 0.584704 | 1.418912 | 2.427x |

事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。
