# step13_compile_comparison 优化分析

上一步瓶颈：手写kernel收益可能已被编译器实现。

改动与原理：torch.compile(fullgraph,dynamic)对F.silu(gate)*up生成真实Inductor/Triton代码。

条件与限制：编译线程1，计时排除首次编译；对照eager和本项目row CTA，不能把kernel局部比率推作模型端到端速度。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/benchmark_advanced.py
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## 编译器融合对照（BF16）

| M,d | compiled ms | eager ms | native ms |
|---|---|---|---|
| 1,7168 | 0.004096 | 0.004096 | 0.004864 |
| 8,7168 | 0.004096 | 0.005120 | 0.004960 |
| 128,4096 | 0.004896 | 0.007168 | 0.005120 |
| 512,7168 | 0.013568 | 0.017408 | 0.011264 |
| 8192,7168 | 0.379712 | 0.630784 | 0.378912 |
