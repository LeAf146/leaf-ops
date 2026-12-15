# step9_attention_prologue 优化分析

上一步瓶颈：QK归一化旋转后落HBM再attention读取。

实现与变化：CTA内按需norm/rope Q/K到shared，直接WMMA QK，再online softmax和FP32输出累加。

约束与取舍：MMA m16n16k16复制单query映射，输出没有norm Q/K全局张量。causal/GQA/d64/128/256均测试。重复计算各key norm开销大，属真实融合但不保证快于成熟FA。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh step9_attention_prologue
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_fusions.py
```

状态：已实现、已编译；已在RTX4090运行；编译器对照的数值差异单独记录。

事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。
