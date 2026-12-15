# step4a_register_resident 优化分析

上一阶段瓶颈：第二趟重读残差。

实现：每线程保留4/8/16/32/64个FP32残差值，规约后直接使用。

具体约束：整行最大16384，最多256线程。最初1024线程配高寄存器variant触发launch资源不足，已限制线程并重新验证。

分析与限制：寄存器并不免费：32元素variant使用198寄存器；占用率和标量指令使它在大H上退化，保留负收益结果。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step4a_register_resident
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --stage step4a_register_resident --bench --full
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。

## 实测BF16、H=4096（CUDA Graph内事件，20样本中位数）

| M | 本阶段ms | 朴素阶段ms | 加速比 |
|---|---|---|---|
| 1 | 0.007168 | 0.010240 | 1.429x |
| 32 | 0.007168 | 0.010240 | 1.429x |
| 1024 | 0.018432 | 0.027648 | 1.500x |
| 8192 | 0.361472 | 0.438272 | 1.212x |
| 65536 | 2.746368 | 3.489792 | 1.271x |
