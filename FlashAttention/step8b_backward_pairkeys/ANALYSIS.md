# step8b_backward_pairkeys 优化分析

上一阶段瓶颈：每key一次dQ atomic。

代码变化与原理：每block处理相邻两key，dQ局部相加后一次atomic，dK/dV保留原子。

适用条件与取舍：dQ原子次数ceil(N/2)，真实减少；不是跨CTA协作，后续有cluster版本。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step8b_backward_pairkeys
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_backward.py --stage step8b_backward_pairkeys
```

## BF16 backward实测

| B,H,Hk,M,N,D / causal | ms | 对atomic基线加速 |
|---|---|---|
| 1,2,1,7,17,32/0 | 0.010240 | 1.066x |
| 1,2,1,7,17,32/1 | 0.010240 | 0.966x |
| 2,4,2,17,31,64/0 | 0.016384 | 1.063x |
| 2,4,2,17,31,64/1 | 0.016384 | 1.063x |
| 1,2,2,31,7,128/0 | 0.009056 | 0.905x |
| 1,2,2,31,7,128/1 | 0.009216 | 1.000x |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
