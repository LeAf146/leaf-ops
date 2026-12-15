# step5_tma_pipeline 优化分析

上一阶段瓶颈：大行数下搬运与计算串行。

实现：SM90a真实TMA三维tensor map装载与写回，1 producer warp + 8 consumer warps，两个stage及full/empty mbarrier握手，persistent CTA循环行。

具体约束：TMA box={128,H/128,1}、128byte shared对齐。消费者256线程用named barrier，生产者预取后续stage。输出在shared中完成，proxy fence后TMA store，bulk wait确认源不再读取才复用。

分析与限制：CUDA12.9面向SM90a交叉编译通过；RTX4090 SM89不运行，正确性与性能待Hopper硬件验证。仅支持H%128==0,H<=16384、stride16B对齐。

## 构建与验证

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh step5_tma_pipeline
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validate_tma.py  # 仅SM90硬件执行
```

状态：已实现、已编译验证；当前硬件不支持，未实机运行。
