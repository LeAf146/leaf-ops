# AddRMSNorm 实现覆盖清单

以[本目录教程](<README.md>)为依据；[项目总览](<../README.md>)提供跨算子的导航、对比与历史验证记录。原始教程保留，已发现的不准确表述在[实现说明](<IMPLEMENTATION.md>)及阶段分析中更正。

| 文档优化/要求 | 对应独立阶段 | 验证状态 |
|---|---|---|
| 三 kernel、残差写回、FP32平方和 | step0_naive_3kernel/kernel.cu | RTX4090 FP16/BF16运行验证 |
| add+sumsq融合，两 kernel | step1_add_sumsq | 同上 |
| 单kernel两趟、CTA级规约和屏障 | step2_fused_two_pass | 同上 |
| 128bit访存、指针对齐、stride与尾部回退 | step3_vector_policy | 同上，含offset1和stride+3/+5 |
| 小/大M的1024/256策略、batch-invariant固定规约 | step3_vector_policy | 跨独立M={1,32,257}输出逐位一致 |
| 寄存器整行驻留 | step4a_register_resident | 运行验证，资源报告保留 |
| shared整行驻留 | step4b_shared_resident | 运行验证 |
| 一warp一行、多个warp处理多行、无block同步 | step4c_warp_rows | 运行验证，H大spill负收益保留 |
| 冗余读取整行后warp规约 | step4d_redundant_warps | 原地安全版与无屏障outplace版均运行验证 |
| 组合向量化与寄存器驻留（继续调优） | step4e_vector_resident | 运行验证 |
| warp specialization、DMA-ahead、两级buffer、TMA load/store、mbarrier | step5_tma_pipeline | SM90a CUDA12.9编译通过；当前SM89不运行 |
| 按M选择普通/流水版本、可调阈值 | dispatch.py | 对支持形状与架构显式分派；SM90分支未实机 |
| FP8 1x128量化、column-major且16B stride对齐scale | step6_fp8_quant | 36组精度布局检查，30组形状计时 |
| RMS折入GEMM mainloop、norm推迟epilogue | step7_norm_gemm | SIMT/TF32 WMMA两条真实路径；32组精度、16组链路计时 |
| TP all-reduce融合 | 不实现 | 需要多卡，按用户要求排除；单卡多CTA未借此排除 |
| eps位置、Gemma 1+gain、FP32平方和 | common与验证脚本 | 运行验证 |
| 空M、H非8倍数、非连续stride、偏移/alias | [validation.py](../tests/AddRMSNorm/validation.py)、[validate_contracts.py](../tests/AddRMSNorm/validate_contracts.py) | 检查；重叠输出显式返回invalid value |
| M={1,32,1024,8192,65536}×H={2048,4096,7168} | [测试结果各 timings 文件](../tests/AddRMSNorm/results/) | 所有普通阶段完整FP16/BF16矩阵；原始样本保留 |
| 硬件流量/吞吐利用率 | 未获得 | ncu ERR_NVGPUCTRPERM；不以模型推算代替计数器 |

语义契约：先将残差和舍入至输入dtype，再对保存的残差做FP32平方和。所有普通阶段、量化阶段统一。residual要求逐位一致，norm输出相对独立FP64参考≤2输入dtype ULP。原始示例混用了未舍入残差平方和，该差异不能凭“融合”忽略。

norm-GEMM单独定义为数学折叠语义：中间norm不舍入落地，因此不能要求和显式BF16中间张量版本bit-exact。FP8转换允许≤1 FP8 ULP边界误差，scale严格对照保存norm。TMA阶段的编译成功只证明工具链接受其代码和指令，硬件正确性/性能仍待Hopper验证。
