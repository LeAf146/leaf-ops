# step14_nvfp4_twolevel_native 阶段分析

上一阶段瓶颈：NVFP4 packed weight/read回浮点。

具体实现：两级NVFP4 packed values和block scale适配CUTLASS真实native operand/layout，globalA*globalB传GEMM epilogue。

适用条件、性能风险：SM100a operator接口编译；输入scale reorder/运行正确性需硬件目标运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build_nvfp4_native.sh
# Blackwell only
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_nvfp4_native.py
```

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
