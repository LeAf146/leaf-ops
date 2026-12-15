# step0_materialized 优化分析

上一阶段瓶颈：S/P落HBM导致O(N²)流量。

代码变化与原理：三个kernel计算QK、softmax、PV，显式保存FP32 scores和probability。

适用条件与取舍：朴素参考；对照所有后续阶段。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step0_materialized
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --stage step0_materialized --bench
```

## 8192完整prefill，d128，单头causal

| dtype | ms | 对朴素加速 | 对前一步加速 |
|---|---|---|---|
| torch.float16 | 20.701183 | 1.000x | 1.000x |
| torch.bfloat16 | 19.566591 | 1.000x | 1.000x |

## BF16小/中尺寸（H2/Hk1，D64，causal）

| M,N | ms |
|---|---|
| 1,128 | 0.018432 |
| 32,128 | 0.018112 |
| 128,128 | 0.022528 |
| 256,256 | 0.041984 |
| 1000,1000 | 0.332800 |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
