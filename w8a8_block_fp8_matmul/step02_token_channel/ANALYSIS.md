# step02_token_channel 阶段分析

上一阶段瓶颈：全局scale受离群值支配。

具体实现：per-row A/per-output-channel B，scale与K无关，逐输出scale外积提到epilogue。

适用条件、性能风险：输入scale独立，FP32 accumulator；记录实测寄存器scale开销。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step02_token_channel
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step02_token_channel
```

## 匹配形状CUDA-event中位数

| dtype | M,N,K | ms | TFLOP/s | vs同形状朴素 | vs上一步 |
|---|---:|---:|---:|---:|---:|
| torch.bfloat16 | 1,128,1024 | 0.008000 | 0.033 | 0.896x | 0.896x |
| torch.bfloat16 | 8,576,1024 | 0.008192 | 1.152 | 1.500x | 1.500x |
| torch.bfloat16 | 128,1024,1024 | 0.009216 | 29.127 | 1.556x | 1.556x |
| torch.bfloat16 | 1024,1024,1024 | 0.056320 | 38.130 | 0.545x | 0.545x |
| torch.bfloat16 | 4096,1024,1024 | 0.184320 | 46.603 | 0.478x | 0.478x |
| torch.float16 | 1,128,1024 | 0.008192 | 0.032 | 1.000x | 1.000x |
| torch.float16 | 8,576,1024 | 0.008192 | 1.152 | 1.500x | 1.500x |
| torch.float16 | 128,1024,1024 | 0.010208 | 26.297 | 1.404x | 1.404x |
| torch.float16 | 1024,1024,1024 | 0.057184 | 37.554 | 0.537x | 0.537x |
| torch.float16 | 4096,1024,1024 | 0.182272 | 47.127 | 0.483x | 0.483x |

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
