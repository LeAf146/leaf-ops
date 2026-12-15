# step16_fp8_output_bias_stochastic 阶段分析

上一阶段瓶颈：低精输出二次读写及随机舍入缺少融合。

具体实现：FP8 MMA到FP32寄存器累加，bias/activation、tile amax和stochastic E4M3量化原位epilogue写。

适用条件、性能风险：10组含尾部与seed重现；输入scale/scale外积只在epilogue生成输出量化scale。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step16_fp8_output_bias_stochastic
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fp8_output.py
```

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
