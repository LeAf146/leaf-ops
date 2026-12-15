# step10_hopper_tma_wgmma 阶段分析

上一阶段瓶颈：细粒scale的SIMT提升吞吐。

具体实现：CUTLASS67 groupwise WGMMA/TMA，真实warp specialization、producer-consumer、FP32 promotion与融合epilogue。

适用条件、性能风险：SM90a编译成功；未在Hopper实机。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build_arch.sh
# Hopper only
./step10_hopper_tma_wgmma/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20
```

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
