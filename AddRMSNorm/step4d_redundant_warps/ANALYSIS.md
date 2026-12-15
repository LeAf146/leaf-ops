# step4d_redundant_warps 优化分析

上一阶段瓶颈：跨warp规约与广播。

实现：四个warp分别读取整行并完整规约，各写不同的四分之一输出，避免跨warp求和。

具体约束：原地接口须保留一次block屏障，防止某warp写回时另一个仍读取；独立outplace接口使用不同输出，真正不需要block屏障。

分析与限制：教程“冗余读取但完全原地且无同步”的描述存在读写竞态；这里明确接口差异而不复现竞态。重复读取是否命中L1未实测。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step4d_redundant_warps
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --stage step4d_redundant_warps --bench --full
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。

## 实测BF16、H=4096（CUDA Graph内事件，20样本中位数）

| M | 本阶段ms | 朴素阶段ms | 加速比 |
|---|---|---|---|
| 1 | 0.012288 | 0.010240 | 0.833x |
| 32 | 0.012288 | 0.010240 | 0.833x |
| 1024 | 0.029696 | 0.027648 | 0.931x |
| 8192 | 0.354304 | 0.438272 | 1.237x |
| 65536 | 2.680832 | 3.489792 | 1.302x |
