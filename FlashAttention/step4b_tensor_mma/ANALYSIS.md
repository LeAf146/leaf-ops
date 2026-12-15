# step4b_tensor_mma 优化分析

上一阶段瓶颈：SIMT点积未利用矩阵核。

代码变化与原理：固定CUTLASS41 SM80 Tensor Core GEMM-softmax-GEMM融合，GQA逐head零拷贝映射。

适用条件与取舍：此实现P经shared，不能替代后续寄存器P教学阶段；M>N bottom-right causal上游unsigned diagonal限制显式返回801。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step4b_tensor_mma
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_tensor.py
```

## 8192完整prefill，d128，单头causal

| dtype | ms | 对朴素加速 | 对前一步加速 |
|---|---|---|---|
| torch.float16 | 0.600064 | 34.498x | 17.723x |
| torch.bfloat16 | 0.599040 | 32.663x | 18.371x |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
