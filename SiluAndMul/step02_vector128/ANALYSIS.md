# step02_vector128 优化分析

上一步瓶颈：16bit标量访存指令数量。

改动与原理：pack8使每线程128bit读写，half2/bf162转float2后成对激活。

条件与限制：该阶段专门测试对齐快路径：d/stride为8倍数且指针16B对齐，interleaved不支持并显式拒绝；下一步添加安全fallback。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step02_vector128
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validation.py --stage step02_vector128 --bench
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## BF16 d7168 实测

| M | split | 本步ms | 朴素ms | 加速比 |
|---|---|---|---|---|
| 1 | 1 | 0.004896 | 0.005120 | 1.046x |
| 8 | 1 | 0.004832 | 0.005120 | 1.060x |
| 128 | 1 | 0.005120 | 0.011136 | 2.175x |
| 512 | 1 | 0.010240 | 0.027648 | 2.700x |
| 8192 | 1 | 0.380640 | 0.687104 | 1.805x |
