# step7_norm_gemm 优化分析

上一阶段瓶颈：独立norm输出张量的写出和下游读取。

实现：先得到残差及平方和，在GEMM mainloop乘gain，归一化因子推迟到epilogue，只写残差和GEMM最终输出。

具体约束：两条真实路径：SIMT FMA 与TF32 WMMA m16n16k8；一个CTA覆盖行和全部N<=4096。TF32路径重复16行以适配WMMA片段，重点验证融合原理，并非高吞吐GEMM最佳形态。

分析与限制：数学折叠消除中间低精度norm舍入，语义是unrounded norm-GEMM；不能与先生成BF16 norm再GEMM宣称bit-exact。WMMA还包含TF32输入舍入，单独列容限。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step7_norm_gemm
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validate_fusions.py
```

状态：已实现、已编译验证；已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。
