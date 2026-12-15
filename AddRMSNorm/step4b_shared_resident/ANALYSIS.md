# step4b_shared_resident 优化分析

上一阶段瓶颈：寄存器驻留的资源压力。

实现：将舍入残差存入动态共享内存，规约后由shared读取输出。

具体约束：共享需求2H字节；当前限制H<=24000，无需超过48KB动态共享上限。

分析与限制：shared读写与同步开销可能高于L1命中下的第二次全局读取；禁止假定减少DRAM流量必然加速。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step4b_shared_resident
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --stage step4b_shared_resident --bench --full
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。

## 实测BF16、H=4096（CUDA Graph内事件，20样本中位数）

| M | 本阶段ms | 朴素阶段ms | 加速比 |
|---|---|---|---|
| 1 | 0.006144 | 0.010240 | 1.667x |
| 32 | 0.004096 | 0.010240 | 2.500x |
| 1024 | 0.015360 | 0.027648 | 1.800x |
| 8192 | 0.315392 | 0.438272 | 1.390x |
| 65536 | 2.509824 | 3.489792 | 1.390x |
