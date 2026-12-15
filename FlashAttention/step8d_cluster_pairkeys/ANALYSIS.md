# step8d_cluster_pairkeys 优化分析

上一阶段瓶颈：两CTA写同一dQ。

代码变化与原理：原生cluster双CTA通过distributed shared合并贡献，rank0一次atomic，两次cluster.sync保证生命周期。

适用条件与取舍：SM100a编译；未运行。它展示两CTA减半dQ原子的真实协作，不声称该dot循环使用tcgen05。

状态：已实现、已目标架构编译；当前SM89不运行，正确性和性能待相应硬件。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step8d_cluster_pairkeys
# SM100 only
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_backward.py --stage step8d_cluster_pairkeys
```

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
