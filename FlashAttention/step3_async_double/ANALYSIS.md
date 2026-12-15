# step3_async_double 优化分析

上一阶段瓶颈：同步装载造成计算空泡。

代码变化与原理：16B cp.async预取、两个KV缓冲、Q和O寄存器、4lane一行。

适用条件与取舍：未对齐或超shared容量明确拒绝。所有CTA线程共同等待缓冲就绪。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step3_async_double
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --stage step3_async_double --bench
```

## 8192完整prefill，d128，单头causal

| dtype | ms | 对朴素加速 | 对前一步加速 |
|---|---|---|---|
| torch.float16 | 10.665984 | 1.941x | 3.100x |
| torch.bfloat16 | 11.313184 | 1.730x | 2.949x |

## BF16小/中尺寸（H2/Hk1，D64，causal）

| M,N | ms |
|---|---|
| 1,128 | 0.180896 |
| 32,128 | 0.178176 |
| 128,128 | 0.178176 |
| 256,256 | 0.350208 |
| 1000,1000 | 1.360640 |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
