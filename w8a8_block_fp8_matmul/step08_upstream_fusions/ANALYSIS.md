# step08_upstream_fusions 阶段分析

上一阶段瓶颈：量化前读取、写回再由GEMM读取。

具体实现：单CTA融合AddRMSNorm(+residual/rms/gamma)、SiLU与乘支路、online attention QK-softmax-PV，输出E4M3/1x128 MN-major scales。

适用条件、性能风险：24组产物直接连step03 block-scale GEMM；接口支持所列D与形状，不冒称任意Python层适配。

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build.sh step08_upstream_fusions
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fusions.py
```

GPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。
