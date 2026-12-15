# step7b_partial_exp_lpt 优化分析

上一阶段瓶颈：MUFU占用及causal长尾。

代码变化与原理：Cody-Waite range reduction+IEEE指数拼装+Horner三次，10/25%元素软件exp，其余硬件；条件rescale和长tile优先。

适用条件与取舍：独立64组精度/计时；fit_exp2保留拟合过程，设备端最大相对误差7.4879e-5。100%作为负收益候选也保留。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step7b_partial_exp_lpt
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_partial_exp.py
```

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
