# step1_add_sumsq 优化分析

上一阶段瓶颈：add 后重新读残差计算平方和。

实现：将残差更新与平方和累积合并，第二 kernel 执行归一化。

具体约束：直接在寄存器中对已经舍入的残差值求平方，避免与朴素阶段产生数值语义漂移。

分析与限制：两次发射，理论数据通路5H；实际L2行为未采集。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step1_add_sumsq
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --stage step1_add_sumsq --bench --full
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。

## 实测BF16、H=4096（CUDA Graph内事件，20样本中位数）

| M | 本阶段ms | 朴素阶段ms | 加速比 |
|---|---|---|---|
| 1 | 0.008192 | 0.010240 | 1.250x |
| 32 | 0.008192 | 0.010240 | 1.250x |
| 1024 | 0.017408 | 0.027648 | 1.588x |
| 8192 | 0.384000 | 0.438272 | 1.141x |
| 65536 | 2.911232 | 3.489792 | 1.199x |
