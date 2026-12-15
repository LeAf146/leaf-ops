# step07_fp8_quant 优化分析

上一步瓶颈：激活写bf16再重读量化。

改动与原理：一warp一组同时计算激活、amax、scale与FP8，支持64/128组与row/column-major scales。

条件与限制：转置scale leading dimension必须4float倍数；尾部合法，valid token不写无效行。FP8<=1 ULP，对比独立FP64激活参考。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step07_fp8_quant
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_quant.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/benchmark_advanced.py
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## FP8 group128转置scale的链路实测

| M,d | 融合ms | 未融合PyTorch ms | 加速比 |
|---|---|---|---|
| 1,7168 | 0.004960 | 0.014304 | 2.884x |
| 8,7168 | 0.005120 | 0.016384 | 3.200x |
| 128,4096 | 0.007168 | 0.022272 | 3.107x |
| 512,7168 | 0.023552 | 0.060416 | 2.565x |
| 8192,7168 | 0.431296 | 2.632704 | 6.104x |
