# FP8 GEMM 总览与复现

## 语义

C[M,N]=A[M,K]×B[N,K]^T。A/B以E4M3保存，累加FP32，输出BF16或FP16。输入以行优先物理形式储存A[M,Kp]、B[Np,Kp]，B每行对应一个输出channel；逻辑GEMM列乘K。mode0 tensor scale，mode1 `sa[M], sb[N]`，mode2 `sa[K/128,Mpad]` 与 `sb[K/128,Nblockpad]`。block scale的scale乘积只对一个K128片段有效，必须分段promotion。

K pad至128、Npad至128（FP8本机mma fragment沿32K、N块可128尾），输入pad为FP8 0且invalid输出predicated。输出类型和activation在统一接口传入，bias加在累加及scale之后；原生FP8输出epilogue另外可做amax/scale/随机舍入。零K输出零，再处理bias/activation。输出累加工作区FP32。

FP8 E4M3离散输入对其未舍入FP64点积的验收：相对输出矩阵范数<0.006，cosine参考通常>=.999，且每项误差受输入绝对乘积和界限约束；窄输出舍入比较另保留严格逐元素差异数。FP32累加误差在结果近零处相对误差不稳定，故逐元素mismatch统计不单独作为失效判据。NVFP4按cos及绝对/归一化误差独立记，不拿FP8门槛冒充精度。

## 19阶段

step00到05是量化模式/通用mma主链；step06实现量化、E8M0和旋转，step07 NVFP4打包，两者是预处理算子；step08 AddRMSNorm/SiLU/Attention融合；step09是真实SM89双缓冲promotion流水；step10/18是Hopper TMA/WGMMA (18还让SFA/SFB也经TMA)，step11到14为Blackwell groupwise、MXFP8、NVFP4和直接两级scale GEMM；step15为量化前Hadamard融合；step16为FP8输出、bias、随机舍入epilogue；step17为decode权重复用。

## 环境和一键复现

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build_sm89.sh
bash build_arch.sh
bash build_four_tma.sh
bash build_nvfp4_native.sh
flock -x /tmp/cuda_ops_gpu.lock python validation.py
flock -x /tmp/cuda_ops_gpu.lock python validate_quant.py
flock -x /tmp/cuda_ops_gpu.lock python validate_nvfp4.py
flock -x /tmp/cuda_ops_gpu.lock python validate_fusions.py
flock -x /tmp/cuda_ops_gpu.lock python validate_fused_rotation.py
flock -x /tmp/cuda_ops_gpu.lock python validate_fp8_output.py
flock -x /tmp/cuda_ops_gpu.lock python validate_decode.py
flock -x /tmp/cuda_ops_gpu.lock python benchmark_matched.py
flock -x /tmp/cuda_ops_gpu.lock python benchmark.py --stage step17_decode_weight_reuse
flock -x /tmp/cuda_ops_gpu.lock python validate_epilogue.py
flock -x /tmp/cuda_ops_gpu.lock python sanitizer_driver.py
python document_results.py
bash verify_arch.sh
```

SM89原生路径mma.sync被SM89执行；SM90 Hopper和SM100 Blackwell工具链为CUDA12.9，目标架构特化必须在同代GPU使用`verify_arch.sh`完成运行正确性/性能。当前4090的verify_arch只报告NOT_EXECUTED。四TMA专用SM90 runner要求D兼容和TMA对齐；NVFP4 native operator验证接口只允许SM100及tile对齐形状。

## 性能

`benchmark_matched.py`以同样M/N/K、dtype、scale模式和预热/事件方法比较stage00-05/09。`benchmark.py --stage step17_decode_weight_reuse`只测M1/M8 decode；其余stage提供M1至M4096 prefill。额外量化/旋转/attention融合保留独立kernel时间；完整量化+GEMM应用端到端应把量化/变换和GEMM相加，而不误把只计GEMM的延迟当整个W8A8层。`results`保留原始样本和相对误差、scale归一化误差、吞吐计算。

4090 NCU计数器受宿主权限ERR_NVGPUCTRPERM限制，不能测DRAM/HMMA/MUFU active。PCIe、权重从HBM次数、供应商峰值是理论/外部数据，不作为实测结论。推荐preill/decode由匹配计时结果决定；下一优化阶段若退化仍保留并标注。

NVIDIA CUTLASS源版本固定nvidia-cutlass4.2.0.0 wheel，已使用的67/72/81 example和headers原许可证完整保留，来源见vendor/SOURCE.md。步骤是本地可复现固定实例化，不在构建时自动下载上游源。
