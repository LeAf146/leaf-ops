# step10_weight_interleave 优化分析

上一步瓶颈：gate/up成对元素不在相邻权重列。

改动与原理：提供真实GPU权重重排kernel，后续GEMM按交错权重取gate/up并epilogue融合。

条件与限制：重排是离线一次成本，性能比较不含每次重排；测试独立核对权重每个元素映射。CTA同时覆盖一对gate/up。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step10_weight_interleave
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_gemm.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/benchmark_advanced.py
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## 融合与未融合投影参考链

| M,K,d | 融合ms | 参考链ms | 加速比 |
|---|---|---|---|
| 1,128,128 | 0.008096 | 0.006144 | 0.759x |
| 8,256,128 | 0.012288 | 0.009216 | 0.750x |
| 128,256,256 | 0.012992 | 0.010016 | 0.771x |
