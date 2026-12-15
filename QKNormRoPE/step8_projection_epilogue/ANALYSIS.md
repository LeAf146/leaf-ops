# step8_projection_epilogue 优化分析

上一步瓶颈：上游QKV投影写出后再norm/rope。

实现与变化：CTA覆盖整个head，projection FP32累加窄化后留shared，直接norm+rope到目标布局，V直接输出。

约束与取舍：真实SIMT dot实现，重点消除QKV中间张量。一次投影四段布局可用offset表达；gate投影未被独立物化消费，不作为gated-attention完整模型API。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh step8_projection_epilogue
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_fusions.py
```

状态：已实现、已编译；已在RTX4090运行；编译器对照的数值差异单独记录。

事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。
