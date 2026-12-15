# step06_quant_precision 阶段分析

上一阶段瓶颈：A/B量化前一轮输入读写。

具体实现：实现tensor/row-channel/1x128x128 scale、E8M0 power2、FP32 upcast、固定正交paired Hadamard和FP8随机舍入。

适用条件、性能风险：134组；symmetric后cos门槛和scale布局原样记录。随机舍入固定seed逐位一致，多seed均值误差已测。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step06_quant_precision
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_quant.py
```

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
