# step7d_native_two_sm 优化分析

上一阶段瓶颈：原生2SM共享MMA资源。

代码变化与原理：真实CUTLASS77 2SM MLA collective；regular适配将C=[K,V,0]、Qlatent=[Q,0,0]，从PV latent输出中取V区间。

适用条件与取舍：SM100a编译，6组嵌入数学实机。普通MHA/GQA/Hdim<=256可映射；causal逐query改变有效KV长度，额外填充/分配/launch使它偏教学，不宣称相同吞吐。

状态：已实现、已目标架构编译；当前SM89不运行，正确性和性能待相应硬件。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build_two_sm.sh
nvcc -std=c++17 -O2 -arch=sm_89 -shared -Xcompiler=-fPIC step7d_native_two_sm/regular_pack.cu -o step7d_native_two_sm/packing-sm89.so
# SM100 runs native; SM89 only validates embedding
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_two_sm.py
```

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
