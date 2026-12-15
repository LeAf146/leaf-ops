# step08_four_stage_quant 优化分析

上一步瓶颈：组装载与激活量化串行。

改动与原理：四组cp.async环形缓冲预取gate/up，128线程__launch_bounds__(128,2)，分组amax后量化。

条件与限制：wait_group根据剩余组数调整，所有stage消费完成syncthreads后复用，支持1/2/3/4/5组短行测试。此快路径d整组、half-split/reversed、16B输入对齐；unsupported显式拒绝。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step08_four_stage_quant
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_quant.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/benchmark_advanced.py
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## FP8 group128转置scale的链路实测

| M,d | 融合ms | 未融合PyTorch ms | 加速比 |
|---|---|---|---|
| 1,7168 | 0.030464 | 0.014176 | 0.465x |
| 8,7168 | 0.030528 | 0.016384 | 0.537x |
| 128,4096 | 0.018592 | 0.021504 | 1.157x |
| 512,7168 | 0.035840 | 0.060128 | 1.678x |
| 8192,7168 | 0.364192 | 2.629632 | 7.220x |
