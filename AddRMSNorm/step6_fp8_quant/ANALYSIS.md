# step6_fp8_quant 优化分析

上一阶段瓶颈：单独norm输出再读取进行量化。

实现：同CTA在shared保留归一化输出，按128元素分组取amax，同时产出低精度norm、E4M3值和scale。

具体约束：scale形状[ceil(H/128),round_up(M,4)]，column-major逻辑[M,group]、leading stride16byte对齐。尾组使用实际元素。scale=max(amax/448,1e-12)。

分析与限制：验证接受FP8<=1 ULP，因为除法的FP32舍入边界会影响tie。单独norm结果使用<=2 ULP标准；scale与保存norm的FP32参考一致。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step6_fp8_quant
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validate_fusions.py
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。
