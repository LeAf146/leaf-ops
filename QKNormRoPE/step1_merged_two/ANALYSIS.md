# step1_merged_two 优化分析

上一步瓶颈：Q/K同构却分开发射。

实现与变化：合并Q/K norm再合并Q/K rope，无split物化。

约束与取舍：scratch只存Q/K归一化行；输入支持显式offset与stride。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh step1_merged_two
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validation.py --stage step1_merged_two
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_variants.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_timings.py
```

状态：已实现、已编译；已在RTX4090运行；编译器对照的数值差异单独记录。

## BF16 Hq32/Hk8/d128实测

| T | 本步ms | 五kernel ms | 加速比 |
|---|---|---|---|
| 1 | 0.005120 | 0.009056 | 1.769x |
| 8 | 0.005120 | 0.009216 | 1.800x |
| 64 | 0.008128 | 0.012960 | 1.594x |
| 128 | 0.010240 | 0.017088 | 1.669x |
| 512 | 0.026400 | 0.040960 | 1.552x |
| 4096 | 0.230400 | 0.317248 | 1.377x |
| 16384 | 0.940032 | 1.418912 | 1.509x |

事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。
