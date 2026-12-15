# step01_scalar_fused 优化分析

上一步瓶颈：中间scratch与第二次launch。

改动与原理：标量grid跨所有输出元素，读取对应gate/up后直接写输出。

条件与限制：三种布局地址显式区分。narrow=1匹配PyTorch拆分舍入位置，narrow=0保留独立精度分支。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step01_scalar_fused
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validation.py --stage step01_scalar_fused --bench
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## BF16 d7168 实测

| M | split | 本步ms | 朴素ms | 加速比 |
|---|---|---|---|---|
| 1 | 1 | 0.004000 | 0.005120 | 1.280x |
| 8 | 1 | 0.004096 | 0.005120 | 1.250x |
| 128 | 1 | 0.007136 | 0.011136 | 1.561x |
| 512 | 1 | 0.017408 | 0.027648 | 1.588x |
| 8192 | 1 | 0.381184 | 0.687104 | 1.803x |
