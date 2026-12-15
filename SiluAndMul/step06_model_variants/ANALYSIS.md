# step06_model_variants 优化分析

上一步瓶颈：模型公式与精度差异被简单融合掩盖。

改动与原理：一warp一行，多warp多行，支持clamp/beta、GPTOSS alpha、Kimi situ、GELU tanh、masked MoE。

条件与限制：三种exp分别精确expf、__expf、ex2.approx.ftz；SiLU精准expf路径逐位对拍PyTorch，fast版本记录差异。GELU负饱和尾部用绝对误差并记录ULP。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step06_model_variants
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validation.py --stage step06_model_variants --bench
```

状态：已实现、已编译；RTX4090实机验证，原始记录在 [测试结果](../../tests/SiluAndMul/results/)。

## BF16 d7168 实测

| M | split | 本步ms | 朴素ms | 加速比 |
|---|---|---|---|---|
| 1 | 1 | 0.059392 | 0.005120 | 0.086x |
| 8 | 1 | 0.059552 | 0.005120 | 0.086x |
| 128 | 1 | 0.060416 | 0.011136 | 0.184x |
| 512 | 1 | 0.060416 | 0.027648 | 0.458x |
| 8192 | 1 | 0.662880 | 0.687104 | 1.037x |
