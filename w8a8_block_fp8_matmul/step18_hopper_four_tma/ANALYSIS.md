# step18_hopper_four_tma 阶段分析

上一阶段瓶颈：SFA/SFB CP.async producer瓶颈及scale未共用pipeline。

具体实现：CUTLASS67 mainloop改scale granularity/major layout使SFA/SFB都满足TMA predicate；A/B/SFA/SFB共同进TMA mbarrier ring stages，WGMMA消费者promotion。

适用条件、性能风险：自定义source override使用CUDA12.9 stage autocarveout，4路TMA阶段sm_90a编译成功；未在Hopper运行。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build_four_tma.sh
# Hopper only
./step18_hopper_four_tma/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20
```

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
