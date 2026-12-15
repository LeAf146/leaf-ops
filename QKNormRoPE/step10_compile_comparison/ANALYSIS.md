# step10_compile_comparison 优化分析

上一步瓶颈：编译器可能已经完成同类融合。

实现与变化：实际torch.compile/Inductor运行QKnorm+rope，对比eager和native。

约束与取舍：emulate_precision_casts=True仍不能保证归约次序逐位一致，BF16抵消点存在少量严格逐元素失败。记录maxabs/严格失败数量/归一化L2误差，不能把此对照标为bitexact正确实现。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
MAX_JOBS=1 TORCHINDUCTOR_COMPILE_THREADS=1 flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_compile.py
```

状态：已实现、已编译；已在RTX4090运行；编译器对照的数值差异单独记录。

事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。
