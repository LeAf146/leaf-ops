# step5b_hopper_cooperative 优化分析

上一阶段瓶颈：MMA和softmax角色混合。

代码变化与原理：TMA load角色与consumer warpgroup分离，named barrier，setmaxnreg再分配。

适用条件与取舍：固定D128/tile128x128；真实CUTLASS88 cooperative。仅编译。

状态：已实现、已目标架构编译；当前SM89不运行，正确性和性能待相应硬件。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build_arch.sh
# Hopper only
./step5b_hopper_cooperative/runner --b=1 --h=4 --q=256 --k=256 --verify --iterations=20
```

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
