# step15_fused_rotation 阶段分析

上一阶段瓶颈：rotation与量化分成多个kernel。

具体实现：在upstream共享tile直接施以128 Hadamard后量化写scale，减少中间BF16/Hadamard buffer。

适用条件、性能风险：必须对A和B采用同一正交变换；12组上游融合GEMM通过。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step15_fused_rotation
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fused_rotation.py
```

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
