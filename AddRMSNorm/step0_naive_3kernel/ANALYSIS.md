# step0_naive_3kernel 优化分析

上一阶段瓶颈：三次发射与全局中间平方和。

实现：分别计算残差、FP32平方和、归一化；三 kernel 是所有后续阶段的语义基线。

具体约束：x+r 先窄回 FP16/BF16，平方和读取保存残差；两个输出分别为原地 x 和 residual。一次性 scratch[M] 由调用者分配。

分析与限制：理论数据通路 6H，另有权重读取和scratch；不能把它当作 DRAM 计数器。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step0_naive_3kernel
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --stage step0_naive_3kernel --bench --full
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。

## 实测BF16、H=4096（CUDA Graph内事件，20样本中位数）

| M | 本阶段ms | 朴素阶段ms | 加速比 |
|---|---|---|---|
| 1 | 0.010240 | 0.010240 | 1.000x |
| 32 | 0.010240 | 0.010240 | 1.000x |
| 1024 | 0.027648 | 0.027648 | 1.000x |
| 8192 | 0.438272 | 0.438272 | 1.000x |
| 65536 | 3.489792 | 3.489792 | 1.000x |
