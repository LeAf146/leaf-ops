# step5a_hopper_tma 优化分析

上一阶段瓶颈：手写地址与cp.async发射。

代码变化与原理：SM90 TMA descriptor及WGMMA的固定64x128x64 collective。

适用条件与取舍：CUDA12.9 SM90a编译，RTX4090不运行。

状态：已实现、已目标架构编译；当前SM89不运行，正确性和性能待相应硬件。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build_arch.sh
# Hopper only
./step5a_hopper_tma/runner --b=1 --h=4 --q=256 --k=256 --verify --iterations=20
```

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
