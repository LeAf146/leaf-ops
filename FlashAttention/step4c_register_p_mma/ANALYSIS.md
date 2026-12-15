# step4c_register_p_mma 优化分析

上一阶段瓶颈：P片上共享写读。

代码变化与原理：原生PTX mma.sync m16n8k16：QK累加器映射的P直接打包成PV的A寄存器片段。

适用条件与取舍：P完全不落shared/global；FP16/BF16概率输入MMA有窄化误差，验收另设容限。Q和O留寄存器。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step4c_register_p_mma
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_register_p.py
```

## 8192完整prefill，d128，单头causal

| dtype | ms | 对朴素加速 | 对前一步加速 |
|---|---|---|---|
| torch.float16 | 8.973952 | 2.307x | 0.067x |
| torch.bfloat16 | 8.973312 | 2.181x | 0.067x |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
