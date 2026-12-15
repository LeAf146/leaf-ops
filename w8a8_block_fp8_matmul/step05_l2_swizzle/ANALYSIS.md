# step05_l2_swizzle 阶段分析

上一阶段瓶颈：B tile跨M block重复读。

具体实现：8个M tile分组并反序N/M分派，提高同一B tile近邻复用。

适用条件、性能风险：边界group保留bijective tile mapping；以匹配测试集报告差值。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step05_l2_swizzle
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step05_l2_swizzle
```

## 匹配形状CUDA-event中位数

| dtype | M,N,K | ms | TFLOP/s | vs同形状朴素 | vs上一步 |
|---|---:|---:|---:|---:|---:|
| torch.bfloat16 | 1,128,1024 | 0.010240 | 0.026 | 0.700x | 0.981x |
| torch.bfloat16 | 8,576,1024 | 0.011008 | 0.857 | 1.116x | 0.930x |
| torch.bfloat16 | 128,1024,1024 | 0.013408 | 20.021 | 1.146x | 0.943x |
| torch.bfloat16 | 1024,1024,1024 | 0.082688 | 25.971 | 0.372x | 0.938x |
| torch.bfloat16 | 4096,1024,1024 | 0.320768 | 26.779 | 0.278x | 0.939x |
| torch.float16 | 1,128,1024 | 0.010240 | 0.026 | 1.000x | 0.987x |
| torch.float16 | 8,576,1024 | 0.010496 | 0.899 | 1.171x | 0.976x |
| torch.float16 | 128,1024,1024 | 0.013568 | 19.784 | 1.132x | 0.927x |
| torch.float16 | 1024,1024,1024 | 0.082752 | 25.951 | 0.371x | 0.940x |
| torch.float16 | 4096,1024,1024 | 0.321408 | 26.726 | 0.277x | 0.937x |

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
