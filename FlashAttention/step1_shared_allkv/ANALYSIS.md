# step1_shared_allkv 优化分析

上一阶段瓶颈：小N反复写读S/P。

代码变化与原理：一次将所有K/V放入共享内存，完整score row片上归一化。

适用条件与取舍：只适用于容量内的小N。超过dynamic shared opt-in返回-2，不改用别的算法冒充。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step1_shared_allkv
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --stage step1_shared_allkv --bench
```

## BF16小/中尺寸（H2/Hk1，D64，causal）

| M,N | ms |
|---|---|
| 1,128 | 0.065536 |
| 32,128 | 0.068608 |
| 128,128 | 0.081920 |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
