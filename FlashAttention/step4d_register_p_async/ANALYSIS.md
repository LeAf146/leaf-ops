# step4d_register_p_async 优化分析

上一阶段瓶颈：寄存器P版本KV仍从全局重复读。

代码变化与原理：在上一步真实MMA基础上组合双缓冲cp.async，使同CTA四warp共享KV tile。

适用条件与取舍：P仍不落地；16B源对齐、D64/128。8192形状相对4c明显提升，但慢于成熟CUTLASS特化。

状态：已实现、已编译并在RTX4090运行验证。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
python prepare_register_p_async.py
bash build.sh step4d_register_p_async
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_register_p.py --stage step4d_register_p_async
```

## 8192完整prefill，d128，单头causal

| dtype | ms | 对朴素加速 | 对前一步加速 |
|---|---|---|---|
| torch.float16 | 1.190912 | 17.383x | 7.535x |
| torch.bfloat16 | 1.191808 | 16.418x | 7.529x |

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
