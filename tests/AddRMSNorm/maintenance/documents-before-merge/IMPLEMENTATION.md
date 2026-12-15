# AddRMSNorm 开发与运行说明

保留原始 README 为教程输入。当前新增12个独立阶段，完整对应关系见 COVERAGE。每个阶段的 kernel.cu 是实现，ANALYSIS 是该步瓶颈、代码变化、测量和适用条件。早期 standalone 测试与 harness 保留于 [测试归档](../tests/AddRMSNorm/legacy/)，历史构建与运行入口也已迁移，不纳入本次新版测试验收；新版入口统一 kernel.cu+rms_run。

## 数值与接口

输入和残差均为FP16/BF16的[M,H]，gain为[H]；x原地输出norm，residual原地写回舍入后的x+residual。允许不同row stride和非16B对齐基址，要求内层stride为1。双输出与gain存储重叠拒绝。M=0不发射，H<=0非法。平方和FP32，eps在均值外加后rsqrt。Gemma通过gemma=1选择1+gain。

通用接口 rms_run(x,r,w,scratch,M,H,xstride,rstride,ystride,eps,dtype,variant,policy,gemma,stream)。dtype0=BF16，1=FP16；ystride必须=xstride；policy0自适应，1固定batch-invariant，64/128/256/512/1024可手动扫描。step6/7有单独融合接口rms_quant/rms_gemm，不允许误走普通rms_run：后者显式notSupported而非静默fallback。

所有普通阶段支持H<=16384（step0-3更宽也可，但验收以文档范围为准）。TMA要求H%128=0、stride16B对齐、SM90；完全不在4090运行。norm-GEMM要求N<=4096，未落地中间norm，采用数学折叠语义，SIMT和TF32路径分开说明。

## 复现

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh all
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --bench --full
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validate_contracts.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validate_fusions.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/benchmark_fusions.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/benchmark_gemm.py
python ../tests/AddRMSNorm/document_results.py  # 仅刷新阶段计时段，保留已有分析结构
```

SM90的单独验证命令见step5分析。编译器12.9可编译SM90a，但这里只报告编译，不报告Hopper性能。

## 测量与结果解释

CUDA Graph内的external events排除Python发射空泡。每个样本恢复原始输入，复制在事件前；5次预热+20样本，保留原始数组与中位数。此处是热缓存/恢复后条件，不能当作冷缓存端到端吞吐。不同阶段语义一致，融合GEMM/量化链另做独立参考。没有把拷贝带宽反推值当实际DRAM流量。

普通阶段FP64参考下norm<=2输入dtype ULP，residual逐位一致。FP8<=1 FP8 ULP；scale形状与值独立核对。四项sanitizer使用纯CUDA driver独立运行，避免PyTorch参考自身的规约内核混入报告。保留原Python racecheck报告，其54项指向at::native::reduce_kernel；自写内核独立报告全部为零。

部分示例（BF16,H4096）：向量两趟M1024约0.0113ms，朴素约0.0276ms；M65536约2.475ms对3.490ms。寄存器、shared、一warp一行、冗余warp在多个形状无收益或退化，仍全部保留。向量驻留在多数形状与向量两趟接近，不依据微小差异默认切换。默认dispatch选择step3，显式prefer_tma才在SM90且大M选择TMA（阈值可调；未校准，不宣称最优）。

FP8融合相对于本项目step3+PyTorch分组量化链，在大M约4倍；该比较包含参考链多kernel与dtype转换成本，不能推为相对成熟库的性能。norm-GEMM自写SIMT/WMMA在所测形状均慢于未融合PyTorch参考，不推荐用于性能生产，保留优化形态与负结果。

## 工具与依赖

默认CUDA12.8/GCC11.4/Python3.12/Torch2.8，TMA由CUDA12.9构建。nvcc、Torch及公共系统依赖见上级environment目录，源码依赖都在common。当前4090 DRAM硬件计数器受宿主机权限限制；Nsight Compute返回ERR_NVGPUCTRPERM。只记录理论流量与实际事件耗时。
