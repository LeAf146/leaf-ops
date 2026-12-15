# step12_quant_gemm 优化分析

上一步瓶颈：融合投影后仍需要独立量化。

改动与原理：双projection累加和激活在同kernel后直接生成FP8与packed E2M1 FP4。

条件与限制：FP8每128 scale，FP4每16 E4M3 block scale加per-tensor FP32二级scale；软件E2M1最近偶数舍入，可在SM89运行。不是声称4090具有Blackwell原生FP4 MMA。此阶段同时输出两种格式，计时不能当单格式性能。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step12_quant_gemm
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_quant_gemm.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_contracts.py
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。
