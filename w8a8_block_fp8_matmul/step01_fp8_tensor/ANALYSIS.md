# step01_fp8_tensor 阶段分析

上一阶段瓶颈：反量化流量和较低BF16 MMA峰值。

具体实现：真实PTX mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32，scale在K和后统一epilogue乘。

适用条件、性能风险：原生Ada SM89可执行。FP8有舍入，记录FP64参考cos/norm/绝对和归一化误差以及strict element mismatch。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step01_fp8_tensor
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step01_fp8_tensor
```

## 匹配形状CUDA-event中位数

| dtype | M,N,K | ms | TFLOP/s | vs同形状朴素 | vs上一步 |
|---|---:|---:|---:|---:|---:|
| torch.bfloat16 | 1,128,1024 | 0.007168 | 0.037 | 1.000x | 1.000x |
| torch.bfloat16 | 8,576,1024 | 0.008192 | 1.152 | 1.500x | 1.500x |
| torch.bfloat16 | 128,1024,1024 | 0.009312 | 28.827 | 1.540x | 1.540x |
| torch.bfloat16 | 1024,1024,1024 | 0.057248 | 37.512 | 0.532x | 0.532x |
| torch.bfloat16 | 4096,1024,1024 | 0.185248 | 46.370 | 0.470x | 0.470x |
| torch.float16 | 1,128,1024 | 0.008032 | 0.033 | 0.892x | 0.892x |
| torch.float16 | 8,576,1024 | 0.008192 | 1.152 | 1.500x | 1.500x |
| torch.float16 | 128,1024,1024 | 0.009216 | 29.127 | 1.667x | 1.667x |
| torch.float16 | 1024,1024,1024 | 0.057344 | 37.449 | 0.536x | 0.536x |
| torch.float16 | 4096,1024,1024 | 0.183648 | 46.774 | 0.474x | 0.474x |

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
