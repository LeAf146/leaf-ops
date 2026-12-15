# step04_persistent 阶段分析

上一阶段瓶颈：CTA逐tile调度。

具体实现：固定grid最多2CTA/SM，循环16x32 tile并做block promotion。

适用条件、性能风险：不预设persistent一定快；对8x576 decode与prefill各测。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step04_persistent
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step04_persistent
```

## 匹配形状CUDA-event中位数

| dtype | M,N,K | ms | TFLOP/s | vs同形状朴素 | vs上一步 |
|---|---:|---:|---:|---:|---:|
| torch.bfloat16 | 1,128,1024 | 0.010048 | 0.026 | 0.713x | 0.924x |
| torch.bfloat16 | 8,576,1024 | 0.010240 | 0.922 | 1.200x | 1.013x |
| torch.bfloat16 | 128,1024,1024 | 0.012640 | 21.237 | 1.215x | 0.990x |
| torch.bfloat16 | 1024,1024,1024 | 0.077568 | 27.685 | 0.396x | 0.776x |
| torch.bfloat16 | 4096,1024,1024 | 0.301056 | 28.533 | 0.296x | 0.632x |
| torch.float16 | 1,128,1024 | 0.010112 | 0.026 | 1.013x | 1.000x |
| torch.float16 | 8,576,1024 | 0.010240 | 0.922 | 1.200x | 1.000x |
| torch.float16 | 128,1024,1024 | 0.012576 | 21.345 | 1.221x | 1.038x |
| torch.float16 | 1024,1024,1024 | 0.077824 | 27.594 | 0.395x | 0.763x |
| torch.float16 | 4096,1024,1024 | 0.301056 | 28.533 | 0.296x | 0.625x |

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
