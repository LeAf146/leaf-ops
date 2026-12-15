# w8a8_block_fp8_matmul 优化项覆盖

状态：SM89 阶段为实机，SM90/SM100 阶段为架构编译，未在4090运行。没有把编译成功写成运行正确。原始 README 原样保留，步骤实现和实测由下表定位。

| README项目 | 阶段 | 实际代码与证据 |
|---|---|---|
| §1 朴素BF16反量化+cuBLAS | step00 | A/B实际物化BF16、FP32输出累加workspace、cuBLAS FP32 compute；54组通过 |
| §2 FP8 mma同步量化、per tensor scale | step01 | SM89原生mma.sync m16n8k32 E4M3，FP32 accum，输出epilogue统一scale；18组通过 |
| §3 per-token/per-channel | step02 | scale与K无关，epilogue外积缩放；18组通过 |
| §4 1x128 A、128x128 B promotion | step03 | 每K128四次K32 mma后分别FFMA promotion；18组通过 |
| §5 persistent CTA loop | step04 | grid限2 CTA/SM并循环16x32输出tile；保留配对性能数据 |
| §5 L2 swizzle | step05 | 8个M tile置换共享B权重驻留；tail解码有效；实测候选 |
| §5 SM89流水与promotion overlap | step09 | cp.async double buffer A/B tile，K128 promotion与预取重叠；18组通过并配对计时 |
| §5 scale MN布局、TMA、WGMMA warp specialization | step10 | CUTLASS67修改ScaleGranularityN=1、SM90 cooperative WGMMA/TMA、全局A/B blockscale；SM90a编译 |
| §5 scale四数据均TMA | step18 | CUTLASS67真实collective在source override中将SFA/SFB TMA阈值改为各自满足；B scale扩展MN-major，4 operand共同TMA pipeline；SM90a编译 |
| §5 n-stage、epilogue | step10/18 | CUTLASS pipeline由shared carveout自动推导 stages；fusion bias/activation/amax/aux原生runner。没有宣称明确mainloop/epilogue overlap实机，CUTLASS schedule中输出流水为目标架构待验 |
| §5 promotion FFMA interleave | step03,10,18 | SM89 `fmaf`多个累加链；Hopper上游CUTLASS实现及CUDA12.9交错编译；保留SASS供审阅 |
| §5 decode权重流量最小 | step17 | M<=8，一warp一个N channel，四路K向量复用B供至8行；10组FP16/BF16验证与计时 |
| §6 tcgen05/TMEM原生block-scaled | step11 | CUTLASS81真实SM100 groupwise FP8软件scale promotion、Cluster2x1、tcgen05/TMEM；与step12/13原生硬件scale分开，SM100a编译 |
| §6 E8M0 MXFP8 | step12 | CUTLASS72c从FP8×FP4 runner特化为E4M3×E4M3 MXFP8/E8M0 scale，SM100a编译 |
| §6 NVFP4 E2M1 / scale factor | step13 | CUTLASS72b真实原生NVFP4 tcgen05/TMEM，SM100a编译 |
| §6 原生block-scaled two-level FP4 GEMM | step14 | 对照CUte/SFA布局，预打包E2M1+E4M3 block+全局FP32 scale直接传入GemmUniversalAdapter；SM100a接口编译，目标机验证脚本待运行 |
| §6 上游AddRMSNorm/SiluAndMul/Attention融合量化 | step08 | 单CTA将Add+RMS或SiluAndMul直接输出E4M3和MN-major1x128scale；QK online-softmax-PV直接输出FP8。24组直接接stage03 GEMM通过 |
| §7 E8M0 upcast | step06 | E8M0 byte到FP32，254 finite exponent/255 NaN；included 134组边界检查 |
| §7 paired Hadamard | step15 | upstream CTA共享数组做带固定正负号的128点Hadamard，A和权重同旋转；12组对照原始GEMM cosine>=.999 |
| §7 NVFP4两级scale | step07/14 | 实际半字节E2M1 nearest pack、block E4M3、全局FP32 secondary scale，10组RoundTrip；直接原生block MMA于14编译 |
| §7 stochastic rounding | step06/16 | FP8随机最近邻以uniform概率选择相邻可表示数；均值/固定seed和MMA epilogue bias后随机写回；输出10组通过 |
| §10 prefill tensor utilization | benchmark_matched | 实际CUDA-event、TFLOP/s粗算来自实测elapsed，仅标算法吞吐；ncu指标权限ERR_NVGPUCTRPERM，无法报告HMMA/DRAM counters |
| §10 decode HBM权重流量 | step17 | 小M权重复用独立kernel，运行验证与benchmark；L1/L2 hit/DRAM量无权限实测 |
| §10 tail、M=1/N=1/K非128、N=576、空输出 | validation + nvfp4 + epilogue | base54+五个stage18各18，异质对齐场景与量化134及EPILOGUE54，均记录 |

README其余内容是供应商宣称峰值或外部历史报告，作为理论/外部事实，不伪造成AutoDL实测。README未提出多卡/分布式优化；故没有单卡方法因多卡理由排除。所有实际CTA集群保留目标SM90/SM100编译阶段。
