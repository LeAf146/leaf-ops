# step03_block_promotion 阶段分析

上一阶段瓶颈：scale在K轴变化。

具体实现：每四个K32 mma累加在FP32 partial，scaleA[m,g]*scaleB[nblock,g]用独立FFMA链promotion。

适用条件、性能风险：块128；A scale物理[Kgroups,Mpad]，B[Kgroups,NblocksPad]。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step03_block_promotion
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step03_block_promotion
```

## 匹配形状CUDA-event中位数

| dtype | M,N,K | ms | TFLOP/s | vs同形状朴素 | vs上一步 |
|---|---:|---:|---:|---:|---:|
| torch.bfloat16 | 1,128,1024 | 0.009280 | 0.028 | 0.772x | 0.772x |
| torch.bfloat16 | 8,576,1024 | 0.010368 | 0.910 | 1.185x | 1.185x |
| torch.bfloat16 | 128,1024,1024 | 0.012512 | 21.454 | 1.228x | 1.228x |
| torch.bfloat16 | 1024,1024,1024 | 0.060160 | 35.696 | 0.511x | 0.511x |
| torch.bfloat16 | 4096,1024,1024 | 0.190368 | 45.123 | 0.468x | 0.468x |
| torch.float16 | 1,128,1024 | 0.010112 | 0.026 | 1.013x | 1.013x |
| torch.float16 | 8,576,1024 | 0.010240 | 0.922 | 1.200x | 1.200x |
| torch.float16 | 128,1024,1024 | 0.013056 | 20.560 | 1.176x | 1.176x |
| torch.float16 | 1024,1024,1024 | 0.059392 | 36.158 | 0.517x | 0.517x |
| torch.float16 | 4096,1024,1024 | 0.188192 | 45.645 | 0.473x | 0.473x |

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
