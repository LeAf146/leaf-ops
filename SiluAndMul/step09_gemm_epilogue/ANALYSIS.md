# step09_gemm_epilogue 优化分析

上一步瓶颈：上游投影2d中间张量写读。

改动与原理：一个CTA同时持有16x16 gate/up双累加，在epilogue执行SwiGLU只写d。

条件与限制：shared分块K32，投影FP32累加，再窄化投影/激活以遵守输入dtype。SIMT实现保留完整上游融合形态；不宣称比成熟tensorcore GEMM快。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step09_gemm_epilogue
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_gemm.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/benchmark_advanced.py
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## 融合与未融合投影参考链

| M,K,d | 融合ms | 参考链ms | 加速比 |
|---|---|---|---|
| 1,128,128 | 0.008192 | 0.007104 | 0.867x |
| 8,256,128 | 0.012288 | 0.009216 | 0.750x |
| 128,256,256 | 0.013120 | 0.010144 | 0.773x |
