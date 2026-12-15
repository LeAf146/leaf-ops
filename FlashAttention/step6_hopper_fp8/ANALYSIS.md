# step6_hopper_fp8 优化分析

上一阶段瓶颈：FP8离群值及操作数布局。

代码变化与原理：双侧一致Hadamard、per-row QK E4M3和scale；recipe_native将scale应用于WGMMA分数，V转置量化与最终dequant。

适用条件与取舍：配方18组在SM89验证；真实WGMMA与逐行scale接口SM90a编译。V采用每head全局scale，QK每行。接口逐head同步，不支持并发调用metadata；不宣称该教学wrapper高性能。

状态：量化/旋转/布局已实机；WGMMA原生接口已SM90a编译，未实机。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
bash build.sh step6_hopper_fp8
bash build_arch.sh
bash build_fp8_recipe_native.sh
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_fp8_recipe.py
# Hopper only
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_fp8_native.py
```

原始样本、最大误差和安全检查见 [测试结果](../../tests/FlashAttention/results/)。事件在CUDA Graph内；一般5次预热后10样本，大8192为3次预热后5样本。缓存与输入固定，此为kernel链计时，不是整模型吞吐。目标架构未运行阶段不作性能估计。
