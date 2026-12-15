# step7a_blackwell_tmem 优化分析

上一阶段瓶颈：矩阵单元加速后softmax校正瓶颈。

代码变化与原理：tcgen05、TMEM累加器与P传递、独立correction warpgroup、persistent grid。

适用条件与取舍：固定256x128x128；SM100a编译，不在SM89运行。

状态：已实现、已目标架构编译；当前SM89不运行，正确性和性能待相应硬件。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build_blackwell.sh
# SM100 only
./step7a_blackwell_tmem/runner --b=1 --h=8 --h_k=2 --q=512 --k=512 --causal --verify --iterations=20
```

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
