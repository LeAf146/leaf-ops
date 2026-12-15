# step07_nvfp4 阶段分析

上一阶段瓶颈：FP8读取字节与scale动态范围。

具体实现：E2M1 packed nibble，E4M3 group scale，FP32 tensor secondary scale；含编/解码。

适用条件、性能风险：10组含BF16/FP16、K tail、nearest-code/bytes/cos。阶段本身非GEMM；step14接真实GEMM。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step07_nvfp4
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_nvfp4.py
```

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
