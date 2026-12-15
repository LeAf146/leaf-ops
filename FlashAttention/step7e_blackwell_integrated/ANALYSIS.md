# step7e_blackwell_integrated 优化分析

上一阶段瓶颈：单独算法比较未进入TMEM关键路径。

代码变化与原理：在真实TMEM softmax中替换25% exp，correction只在warp需要时执行TMEM rescale，persistent LPT反序Q+8head轮转swizzle。

适用条件与取舍：CUDA12.9 SM100a编译；head swizzle120组双射检查。未在SM100实机，不能报性能。所有TMEM指令在完整warp内一致执行。

状态：已实现、已目标架构编译；当前SM89不运行，正确性和性能待相应硬件。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build_integrated_blackwell.sh
python ../tests/FlashAttention/validate_scheduler.py
# SM100 only
./step7e_blackwell_integrated/runner --b=1 --h=8 --h_k=2 --q=512 --k=512 --causal --verify --iterations=20
./step7e_blackwell_integrated/runner --b=2 --h=8 --h_k=2 --varlen --varlen-q=127:257 --varlen-k=129:259 --causal --verify --iterations=20
```

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
