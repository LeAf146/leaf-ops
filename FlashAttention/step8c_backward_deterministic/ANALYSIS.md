# step8c_backward_deterministic 优化分析

上一阶段瓶颈：原子非确定性。

代码变化与原理：每dQ按key固定顺序，每dK/dV按GQA和query固定顺序，无atomic。

适用条件与取舍：12组FP64 autograd且重复逐位一致；小shape可能快，大shape未必，记录真实时延。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step8c_backward_deterministic
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_backward.py --stage step8c_backward_deterministic
```

## BF16 backward实测

| B,H,Hk,M,N,D / causal | ms | 对atomic基线加速 |
|---|---|---|
| 1,2,1,7,17,32/0 | 0.013312 | 0.820x |
| 1,2,1,7,17,32/1 | 0.013312 | 0.743x |
| 2,4,2,17,31,64/0 | 0.018432 | 0.944x |
| 2,4,2,17,31,64/1 | 0.018432 | 0.944x |
| 1,2,2,31,7,128/0 | 0.011264 | 0.727x |
| 1,2,2,31,7,128/1 | 0.011264 | 0.818x |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
