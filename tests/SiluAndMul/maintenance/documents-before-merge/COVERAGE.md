# SiluAndMul 文档优化项对应

| 文档项 | 独立阶段 | 状态 |
|---|---|---|
| 两kernel标量基线 | step00_two_kernel | 编译运行通过 |
| 标量单kernel融合 | step01_scalar_fused | 编译运行通过 |
| 128-bit + packed双元素转换 | step02_vector128 | 编译运行通过 |
| row CTA + stride/alignment fallback | step03_row_alignment | 编译运行通过 |
| SM100 256-bit load/store | step04_vector256 | SM100a CUDA12.9编译通过，未运行 |
| 小batch row split | step05_row_split | split1/2/4/8实测 |
| 精度位置、三种exp、clamp/GPTOSS/Kimi/GELU、masked MoE、三种布局 | step06_model_variants | 186组记录通过；基础阶段794组通过 |
| FP8 group64/128、scale转置布局 | step07_fp8_quant | 编译运行通过 |
| 四级异步流水、launch_bounds | step08_four_stage_quant | cp.async四缓冲编译与短行尾部运行通过 |
| 上游GEMM epilogue | step09_gemm_epilogue | 编译运行与性能对比通过 |
| gate/up权重重排、同tile配对 | step10_weight_interleave | 同上，离线重排映射逐位核对 |
| MoE投影融合 | step11_moe_gemm | 编译运行及masked路由验证通过 |
| epilogue直接FP8/FP4+scale | step12_quant_gemm | 8组精度、6组计时；软件E2M1+双scale |
| torch.compile对比与推荐 | step13_compile_comparison | 实际Inductor编译，10组形状对比 |

普通验收：独立FP64参考，SiLU系列<=2输入dtype ULP；GELU饱和负尾部接近零时FP32 tanh舍入引起ULP放大，采用rtol BF16 .01/FP16 .002 + atol 2e-5，仍记录ULP，不宣称bit-exact。显式narrow=1对应先窄回激活再乘，narrow=0为单次输出舍入语义。朴素两kernel阶段天然有中间输入dtype舍入，仅narrow=1被验收。

原始文档保持。多卡优化本算子无额外排除项。单卡多CTA未排除。
