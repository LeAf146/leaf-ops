# step6_sm90_pdl 优化分析

上一步瓶颈：上游尾部与下游prologue串行。

实现与变化：真实producer复制QKV、TriggerProgrammaticLaunchCompletion后执行独立tail计算；消费者cudaGridDependencySynchronize等待所需数据，再norm/rope。

约束与取舍：cudaLaunchKernelEx启用programmaticStreamSerializationAllowed，CUDA12.9 SM90a编译。RTX4090未执行，验证脚本在其他架构明确退出。额外复制成本使demo不可等同真实生产上游融合收益。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh step6_sm90_pdl
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_pdl.py # 仅SM90运行
```

状态：已实现、已编译；当前SM89未运行，待Hopper验证。

事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。
