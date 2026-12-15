# step7c_twocta_deterministic 优化分析

上一阶段瓶颈：一个CTA顺序处理全部K。

代码变化与原理：两CTA独立online softmax，保存(m,l,O)后固定次序稳定merge。

适用条件与取舍：这是算法split-K，明确不同于原生2SM MMA。20组精度/确定性/计时，额外partial流量和launch可能变慢。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step7c_twocta_deterministic
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/benchmark_splitk.py
```

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
