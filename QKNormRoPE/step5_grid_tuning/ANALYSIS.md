# step5_grid_tuning 优化分析

上一步瓶颈：block顺序及每CTA head数影响小batch。

实现与变化：grid两种顺序与1/2/4/8warp配置，按测量选取。

约束与取舍：112个配置逐位对拍同规约拆分基线；只在实测形状上做推荐，不宣称统一最佳。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh step5_grid_tuning
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validation.py --stage step5_grid_tuning
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_variants.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_timings.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_grid.py
```

状态：已实现、已编译；已在RTX4090运行；编译器对照的数值差异单独记录。

## BF16 Hq32/Hk8/d128实测

| T | 本步ms | 五kernel ms | 加速比 |
|---|---|---|---|
| 1 | 0.004800 | 0.009056 | 1.887x |
| 8 | 0.004384 | 0.009216 | 2.102x |
| 64 | 0.005120 | 0.012960 | 2.531x |
| 128 | 0.006144 | 0.017088 | 2.781x |
| 512 | 0.013408 | 0.040960 | 3.055x |
| 4096 | 0.109568 | 0.317248 | 2.895x |
| 16384 | 0.447168 | 1.418912 | 3.173x |

事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。
