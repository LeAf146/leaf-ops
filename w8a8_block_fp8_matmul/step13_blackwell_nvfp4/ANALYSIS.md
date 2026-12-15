# step13_blackwell_nvfp4 阶段分析

上一阶段瓶颈：NVFP4输入仍转换或软件反量化。

具体实现：CUTLASS72实例化原生NVFP4 E2M1+E4M3 scale tcgen05/TMEM。

适用条件、性能风险：SM100a编译；未实机。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build_arch.sh
# Blackwell only
./step13_blackwell_nvfp4/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20
```

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
