# step4e_vector_resident 优化分析

上一阶段瓶颈：标量驻留版本访存指令过多。

实现：组合128bit向量访存与寄存器保留，按容量选择每线程pack个数。

具体约束：仍保留标量fallback，保持同一舍入位置。对大H限制线程256，防止总寄存器超限。

分析与限制：它是根据前述负收益实测继续调优的组合版本；与step3接近时不宣称显著提升。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step4e_vector_resident
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --stage step4e_vector_resident --bench --full
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。

## 实测BF16、H=4096（CUDA Graph内事件，20样本中位数）

| M | 本阶段ms | 朴素阶段ms | 加速比 |
|---|---|---|---|
| 1 | 0.004256 | 0.010240 | 2.406x |
| 32 | 0.004096 | 0.010240 | 2.500x |
| 1024 | 0.012288 | 0.027648 | 2.250x |
| 8192 | 0.297056 | 0.438272 | 1.475x |
| 65536 | 2.471936 | 3.489792 | 1.412x |
