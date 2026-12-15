# step7_variants 优化分析

上一步瓶颈：模型位置编码和norm变体不可混用。

实现与变化：Gemma、partial rotary、d256两级规约，以及GPU cache生成YaRN/LongRoPE/mRoPE两种sections。

约束与取舍：cache生成位置为[T,3]，输出[T,R/2,2]；mRoPE contiguous按section拼接，interleaved轮转三个axis且遵守各自宽度。LongRoPE factors由调用者按上下文选好。YaRN beta过渡公式有54组独立检查。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh step7_variants
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validation.py --stage step7_variants
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_variants.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_timings.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_variants.py
```

状态：已实现、已编译；已在RTX4090运行；编译器对照的数值差异单独记录。

## BF16 Hq32/Hk8/d128实测

| T | 本步ms | 五kernel ms | 加速比 |
|---|---|---|---|
| 1 | 0.004096 | 0.009056 | 2.211x |
| 8 | 0.004160 | 0.009216 | 2.215x |
| 64 | 0.005120 | 0.012960 | 2.531x |
| 128 | 0.006144 | 0.017088 | 2.781x |
| 512 | 0.012288 | 0.040960 | 3.333x |
| 4096 | 0.109248 | 0.317248 | 2.904x |
| 16384 | 0.446464 | 1.418912 | 3.178x |

事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。
