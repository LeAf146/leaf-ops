# step17_decode_weight_reuse 阶段分析

上一阶段瓶颈：M很小时CTA不足及权重复读。

具体实现：一warp服务输出column，循环K、FP8权重每channel只global load一次，复用于所有M<=8 token，再reduce/promotion。

适用条件、性能风险：10组实机；只适用M<=8。不可用N大的prefill测试结果代表decode。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step17_decode_weight_reuse
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_decode.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/benchmark.py --stage step17_decode_weight_reuse
```

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
