# QKNormRoPE 实现与复现

原始README保持未改。step0..10各目录保存独立operator.cu或编译对照、ANALYSIS；公共实现集中common/kernels.cuh/entry.cuh。Params/Args C ABI以显式offset、row stride、位置、页表和cache类型表达真实模型布局。

## 数值契约

输入FP16/BF16；Q/K每head FP32平方和、eps、gain后窄回输入dtype，再按NeoX half-split或GPTJ interleaved旋转。partial rotary只对前R维旋转，其余保留norm值；V不norm/rope。拆分基线和融合阶段在相同归约树下比较，常规阶段<=2 ULP/rtol=.02 BF16/.003 FP16；低精度cos/sin按cache dtype每步窄化，故与拆分低精度路径一致。

Q head数必须是KV head数整数倍；GQA映射h/(Hq/Hk)。packed原地模式paged=2/q_head_major=2，Q/K/V从一行的qoff/koff/voff读写，gate及padding不改变；paged=1使用seq/cache_pos/block_table间接物理页，并支持K/V FP16/FP8/输入dtype。无效页、非法索引、缺指针由ABI检查拒绝。

## 复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh all
flock -x /tmp/cuda_ops_gpu.lock python validation.py --bench
flock -x /tmp/cuda_ops_gpu.lock python validate_variants.py
flock -x /tmp/cuda_ops_gpu.lock python validate_inplace.py
flock -x /tmp/cuda_ops_gpu.lock python benchmark_grid.py
flock -x /tmp/cuda_ops_gpu.lock python benchmark_timings.py
flock -x /tmp/cuda_ops_gpu.lock python validate_fusions.py
MAX_JOBS=1 TORCHINDUCTOR_COMPILE_THREADS=1 flock -x /tmp/cuda_ops_gpu.lock python benchmark_compile.py
```

PDL真实路径用CUDA12.9编译SM90a，目标Hopper执行：`flock -x /tmp/cuda_ops_gpu.lock python validate_pdl.py`；RTX4090入口明确退出，不把交叉编译当运行。QKV投影和attention prologue是自写真实融合路径；WMMA prologue为单query教学映射，不声称成熟FlashAttention性能。

## 测量与限制

CUDA Graph内部事件，5次预热、15/20样本；保存原始样本。结果是热缓存kernel链，不是端到端模型收益。112组grid/warp配置逐位对拍拆分基线。attention融合22组通过；compile对照10组实际运行，但BF16存在编译器重排导致少量严格元素差异，记录normalized L2/maxabs，不能宣称bit-exact。Nsight Compute计数器受ERR_NVGPUCTRPERM，只有Event/nsys可用。

独立纯CUDA驱动的memcheck/racecheck/synccheck/initcheck报告保存在results，验证所有SM89阶段及投影/attention融合；SM90 PDL待目标硬件。推荐默认step5或step3取决于实际112组测量；prefill和decode需分开选。文档中“14-15x”和2-3%端到端数字不是本机结论。
