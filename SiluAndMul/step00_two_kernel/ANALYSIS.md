# step00_two_kernel 优化分析

上一步瓶颈：激活与乘法分别发射。

改动与原理：将gate激活先窄回输入dtype存scratch[M,d]，再读up相乘。

条件与限制：两kernel的理论数据访问为5d（读gate写scratch读scratch读up写out），原文写4d少计了一次。仅narrow=1；narrow=0显式拒绝。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step00_two_kernel
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validation.py --stage step00_two_kernel --bench
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## BF16 d7168 实测

| M | split | 本步ms | 朴素ms | 加速比 |
|---|---|---|---|---|
| 1 | 1 | 0.005120 | 0.005120 | 1.000x |
| 8 | 1 | 0.005120 | 0.005120 | 1.000x |
| 128 | 1 | 0.011136 | 0.011136 | 1.000x |
| 512 | 1 | 0.027648 | 0.027648 | 1.000x |
| 8192 | 1 | 0.687104 | 0.687104 | 1.000x |
