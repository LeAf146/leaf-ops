# step4c_warp_rows 优化分析

上一阶段瓶颈：block级规约与屏障。

实现：一warp一行，一CTA四行，所有累积与行内规约在寄存器和shuffle完成。

具体约束：tail warp整体返回，不在部分lane上执行完整mask shuffle。不同warp处理不同输出行，无需block屏障。

分析与限制：H大时寄存器溢出：H=16384对应variant有1080字节spill stores/loads。该实现不能因变慢省略。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step4c_warp_rows
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --stage step4c_warp_rows --bench --full
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。

## 实测BF16、H=4096（CUDA Graph内事件，20样本中位数）

| M | 本阶段ms | 朴素阶段ms | 加速比 |
|---|---|---|---|
| 1 | 0.031744 | 0.010240 | 0.323x |
| 32 | 0.031744 | 0.010240 | 0.323x |
| 1024 | 0.032768 | 0.027648 | 0.844x |
| 8192 | 1.423648 | 0.438272 | 0.308x |
| 65536 | 11.592704 | 3.489792 | 0.301x |
