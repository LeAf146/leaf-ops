# step8a_backward_atomic 优化分析

上一阶段瓶颈：backward多CTA写同梯度。

代码变化与原理：先计算dS=P*(dO*V-dO*O)*scale，然后按query-key原子累积dQ/dK/dV。

适用条件与取舍：FP64 autograd12组；原子顺序可不确定。这里显式提供P和O输入，便于阶段比较。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step8a_backward_atomic
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_backward.py --stage step8a_backward_atomic
```

## BF16 backward实测

| B,H,Hk,M,N,D / causal | ms | 对atomic基线加速 |
|---|---|---|
| 1,2,1,7,17,32/0 | 0.010912 | 1.000x |
| 1,2,1,7,17,32/1 | 0.009888 | 1.000x |
| 2,4,2,17,31,64/0 | 0.017408 | 1.000x |
| 2,4,2,17,31,64/1 | 0.017408 | 1.000x |
| 1,2,2,31,7,128/0 | 0.008192 | 1.000x |
| 1,2,2,31,7,128/1 | 0.009216 | 1.000x |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
