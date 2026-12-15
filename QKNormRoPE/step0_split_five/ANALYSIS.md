# step0_split_five 优化分析

上一步瓶颈：拆分和中间张量往返。

实现与变化：物理split QKV后分别Q/K norm和Q/K rope，共五kernel，V在K rope时写目标。

约束与取舍：FP32平方和，norm窄回输入dtype；cache为预选的每token[R/2,2]，FP32或输入dtype。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh step0_split_five
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validation.py --stage step0_split_five
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_variants.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_timings.py
```

状态：已实现、已编译；已在RTX4090运行；编译器对照的数值差异单独记录。

## BF16 Hq32/Hk8/d128实测

| T | 本步ms | 五kernel ms | 加速比 |
|---|---|---|---|
| 1 | 0.009056 | 0.009056 | 1.000x |
| 8 | 0.009216 | 0.009216 | 1.000x |
| 64 | 0.012960 | 0.012960 | 1.000x |
| 128 | 0.017088 | 0.017088 | 1.000x |
| 512 | 0.040960 | 0.040960 | 1.000x |
| 4096 | 0.317248 | 0.317248 | 1.000x |
| 16384 | 1.418912 | 1.418912 | 1.000x |

事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。
