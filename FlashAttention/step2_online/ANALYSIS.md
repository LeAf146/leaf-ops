# step2_online 优化分析

上一阶段瓶颈：全部KV不能常驻。

代码变化与原理：tile32流式装载KV，FP32 running max/l/O稳定更新。

适用条件与取舍：Q/K点积及概率乘V为SIMT，展示算法而非Tensor Core性能。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step2_online
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --stage step2_online --bench
```

## 8192完整prefill，d128，单头causal

| dtype | ms | 对朴素加速 | 对前一步加速 |
|---|---|---|---|
| torch.float16 | 33.068768 | 0.626x | 0.626x |
| torch.bfloat16 | 33.358849 | 0.587x | 0.587x |

## BF16小/中尺寸（H2/Hk1，D64，causal）

| M,N | ms |
|---|---|
| 1,128 | 0.084992 |
| 32,128 | 0.086816 |
| 128,128 | 0.086016 |
| 256,256 | 0.168800 |
| 1000,1000 | 0.771072 |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
