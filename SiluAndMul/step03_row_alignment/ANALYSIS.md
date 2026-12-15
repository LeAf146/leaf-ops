# step03_row_alignment 优化分析

上一步瓶颈：flat调度与未对齐输入。

改动与原理：一行一CTA，适用时128bit；非对齐、tail、interleaved自动执行真实标量内核。

条件与限制：同时检查输入输出指针与行stride，不以contiguous代替指针对齐。min(max32,1024,roundup(d/8))线程。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step03_row_alignment
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validation.py --stage step03_row_alignment --bench
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## BF16 d7168 实测

| M | split | 本步ms | 朴素ms | 加速比 |
|---|---|---|---|---|
| 1 | 1 | 0.014560 | 0.005120 | 0.352x |
| 8 | 1 | 0.004864 | 0.005120 | 1.053x |
| 128 | 1 | 0.005824 | 0.011136 | 1.912x |
| 512 | 1 | 0.011264 | 0.027648 | 2.455x |
| 8192 | 1 | 0.379712 | 0.687104 | 1.810x |
