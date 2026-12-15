# step09_async_pipeline 阶段分析

上一阶段瓶颈：K128块operand/scale搬运周期。

具体实现：SM89 cp.async双缓冲K/V，mma.sync后promotion并CTA持久化、tile swizzle。

适用条件、性能风险：18组实机；资源/吞吐需对照step03/4/5的匹配计时。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step09_async_pipeline
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step09_async_pipeline
```

## 匹配形状CUDA-event中位数

| dtype | M,N,K | ms | TFLOP/s | vs同形状朴素 | vs上一步 |
|---|---:|---:|---:|---:|---:|
| torch.bfloat16 | 1,128,1024 | 0.008192 | 0.032 | 0.875x | 1.250x |
| torch.bfloat16 | 8,576,1024 | 0.008192 | 1.152 | 1.500x | 1.344x |
| torch.bfloat16 | 128,1024,1024 | 0.011968 | 22.429 | 1.283x | 1.120x |
| torch.bfloat16 | 1024,1024,1024 | 0.069472 | 30.911 | 0.442x | 1.190x |
| torch.bfloat16 | 4096,1024,1024 | 0.267968 | 32.056 | 0.332x | 1.197x |
| torch.float16 | 1,128,1024 | 0.008192 | 0.032 | 1.250x | 1.250x |
| torch.float16 | 8,576,1024 | 0.008224 | 1.148 | 1.494x | 1.276x |
| torch.float16 | 128,1024,1024 | 0.012032 | 22.310 | 1.277x | 1.128x |
| torch.float16 | 1024,1024,1024 | 0.069472 | 30.911 | 0.442x | 1.191x |
| torch.float16 | 4096,1024,1024 | 0.270240 | 31.786 | 0.329x | 1.189x |

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
