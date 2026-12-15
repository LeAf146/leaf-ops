# SiluAndMul 实现与复现

原始README保留为输入教程，14个step分别保存真实实现和ANALYSIS。完整映射见COVERAGE。普通ABI在common/ops.cuh；step07/08是量化ABI，step09..12是投影GEMM ABI，step13为实际torch.compile实现。

## 契约

输入行是2d元素，输出d，支持gate/up half-split、reversed、interleaved。FP16/BF16，inner stride1；row stride可有padding，128/256bit阶段有额外对齐约束。narrow=1先窄化激活再乘up，与PyTorch拆分路径一致；narrow=0是另一种舍入语义。朴素两kernel天然中间窄化，拒绝narrow=0。输出与输入不允许相同基址，调用者应提供独立存储。

模型变体包括clamp、GPTOSS alpha、Kimi situ、GELU tanh和valid token mask。普通SiLU独立FP64参考<=2 ULP；精确expf的主路径在32x7168随机样本对PyTorch逐位一致。fast exp/ex2结果单独记录。GELU负尾部接近零时tanh FP32饱和产生较大ULP数字但绝对误差很小，因此rtol BF16 .01/FP16 .002+atol2e-5，仍保留ULP值。

量化组64/128，row-major或转置scale（转置leading stride16B对齐）。四级cp.async只接收整组、16B对齐、非交错布局，不支持项显式拒绝。独立模型参照、尾组、转置、1..5组短行、masked行均单独验证。

上游投影真实计算gate/up双累加，并将激活留在epilogue。权重交错由独立GPU reorder实际生成，MoE分专家与valid行。FP4采用软件E2M1编码、每16 E4M3 scale+FP32 tensor二级scale，SM89可执行；不是声称使用Blackwell原生FP4 MMA。step12同时输出FP8和FP4，计时也是双输出成本。

## 复现命令

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh all
flock -x /tmp/cuda_ops_gpu.lock python validation.py --bench
flock -x /tmp/cuda_ops_gpu.lock python validation.py --stage step06_model_variants --bench
flock -x /tmp/cuda_ops_gpu.lock python validate_quant.py
flock -x /tmp/cuda_ops_gpu.lock python validate_gemm.py
flock -x /tmp/cuda_ops_gpu.lock python validate_quant_gemm.py
flock -x /tmp/cuda_ops_gpu.lock python validate_contracts.py
flock -x /tmp/cuda_ops_gpu.lock python validate_extra.py
MAX_JOBS=1 TORCHINDUCTOR_COMPILE_THREADS=1 flock -x /tmp/cuda_ops_gpu.lock python benchmark_advanced.py
python document_results.py
```

step04由CUDA12.9编译SM100a，SASS确认LDG/STG .256。当前4090不运行，目标硬件用validate_sm100.py。其余CUDA阶段实机验证；step13实际Inductor编译并执行，首次编译排除在计时外。

## 测量与推荐

5次预热、20次样本，CUDA Graph内event中位数；原始数组都保存。热输入缓存条件明确，不能当冷HBM或模型端到端速度。row split逐shape扫描1/2/4/8，不能把小batch收益当通用结论。默认建议step03支持面广；精确要求用expf+narrow1；fast math单独选择。quant需要时根据结果选step07/08，不假设四级一定快。投影融合SIMT实现体现减少中间写读的优化，但相对torch高性能GEMM未必占优，阶段分析保留实测负收益。

四项sanitizer分别覆盖普通/量化及GEMM/量化epilogue，纯CUDA驱动避免参考框架核函数混入。DRAM硬件计数器受宿主机权限限制，不报告伪造的带宽利用率。原文的流量计数与“9倍普适收益”等未经本机验证的数字不作为本项目结论。
