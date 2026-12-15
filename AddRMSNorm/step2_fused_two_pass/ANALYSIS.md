# step2_fused_two_pass 优化分析

上一阶段瓶颈：两个 kernel 的中间scratch与启动开销。

实现：一CTA一行，第一趟更新残差并归约，第二趟重新读取残差归一化。

具体约束：warp shuffle + shared 两级FP32归约；block同步确保残差更新在重读之前完成。

分析与限制：全局指令流量仍有第二趟读取；只有缓存命中时才能接近4H DRAM流量，当前无硬件计数器不得断言。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step2_fused_two_pass
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --stage step2_fused_two_pass --bench --full
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。

## 实测BF16、H=4096（CUDA Graph内事件，20样本中位数）

| M | 本阶段ms | 朴素阶段ms | 加速比 |
|---|---|---|---|
| 1 | 0.007168 | 0.010240 | 1.429x |
| 32 | 0.007168 | 0.010240 | 1.429x |
| 1024 | 0.016384 | 0.027648 | 1.688x |
| 8192 | 0.313344 | 0.438272 | 1.399x |
| 65536 | 2.513920 | 3.489792 | 1.388x |
