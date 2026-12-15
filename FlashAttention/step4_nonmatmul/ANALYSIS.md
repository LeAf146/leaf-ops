# step4_nonmatmul 优化分析

上一阶段瓶颈：softmax非矩阵指令。

代码变化与原理：快速__expf、m不变不缩放O、最后一次除l、sequence tile并行。

适用条件与取舍：状态FP32。实测不一定比上一步快，保留全部数据。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step4_nonmatmul
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --stage step4_nonmatmul --bench
```

## 8192完整prefill，d128，单头causal

| dtype | ms | 对朴素加速 | 对前一步加速 |
|---|---|---|---|
| torch.float16 | 10.635168 | 1.946x | 1.003x |
| torch.bfloat16 | 11.004768 | 1.778x | 1.028x |

## BF16小/中尺寸（H2/Hk1，D64，causal）

| M,N | ms |
|---|---|
| 1,128 | 0.174080 |
| 32,128 | 0.171872 |
| 128,128 | 0.171968 |
| 256,256 | 0.337920 |
| 1000,1000 | 1.309504 |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
