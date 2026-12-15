# step4_layout_cache 优化分析

上一步瓶颈：split/reshape/cache scatter的额外往返。

实现与变化：共享warp内核以不同参数直接读取packed QKV或[q,gate,k,v]、任意row stride并直接输出head-major Q和paged K/V。

约束与取舍：CacheT支持输入dtype/FP16/FP8，页表映射(seq,cache_pos/blocksize)到物理page；负slot和无效page不写。packed原地模式paged=2,q_head_major=2使用实际row stride且跳过V自拷贝。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh step4_layout_cache
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validation.py --stage step4_layout_cache
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_variants.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_timings.py
```

状态：已实现、已编译；已在RTX4090运行；编译器对照的数值差异单独记录。

## BF16 Hq32/Hk8/d128实测

| T | 本步ms | 五kernel ms | 加速比 |
|---|---|---|---|
| 1 | 0.005248 | 0.009056 | 1.726x |
| 8 | 0.004096 | 0.009216 | 2.250x |
| 64 | 0.005216 | 0.012960 | 2.485x |
| 128 | 0.006144 | 0.017088 | 2.781x |
| 512 | 0.012288 | 0.040960 | 3.333x |
| 4096 | 0.109568 | 0.317248 | 2.895x |
| 16384 | 0.446464 | 1.418912 | 3.178x |

事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。
