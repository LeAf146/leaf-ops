# step3_vector_policy 优化分析

上一阶段瓶颈：16位标量访存的指令数量。

实现：128位pack8装载/写回，并检查宽度、行步长与三个指针的16字节对齐；不满足时真实标量路径处理。

具体约束：按行数选择最大1024/256线程；policy=1固定最大1024以保持跨batch规约次序。固定的是针对同一H的策略，实际线程数不超过有效数据需要。

分析与限制：11008可以被8整除，教程把它列作非8倍数是错误示例；测试使用127、129与偏移1元素。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step3_vector_policy
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --stage step3_vector_policy --bench --full
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。

## 实测BF16、H=4096（CUDA Graph内事件，20样本中位数）

| M | 本阶段ms | 朴素阶段ms | 加速比 |
|---|---|---|---|
| 1 | 0.004160 | 0.010240 | 2.462x |
| 32 | 0.004480 | 0.010240 | 2.286x |
| 1024 | 0.011264 | 0.027648 | 2.455x |
| 8192 | 0.295936 | 0.438272 | 1.481x |
| 65536 | 2.475008 | 3.489792 | 1.410x |
