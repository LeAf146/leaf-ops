# FlashAttention 文档优化覆盖

状态术语：实机=RTX4090 SM89实际执行并保留结果；编译=生成目标架构机器码，未运行，不代表目标硬件正确性或性能已通过。

| 原始文档项目 | 对应阶段/实现 | 验证证据 |
|---|---|---|
| §1 三kernel，物化S/P | step0_materialized | 72基础记录+8192全输出，实机 |
| §2 全K/V片上驻留 | step1_shared_allkv | 小N实机，超shared容量明确拒绝 |
| §3 online softmax m/l/O | step2_online | FP32状态，causal/GQA/varlen/尾部实机 |
| §4 Q驻留、K/V双缓冲cp.async、4lane shuffle | step3_async_double | 实机；16B源对齐与shared opt-in |
| §5 fast exp、late divide、conditional rescale、sequence grid | step4_nonmatmul | 实机；负收益记录保留 |
| §5 Tensor Core GEMM→softmax→GEMM | step4b_tensor_mma | CUTLASS41固定特化，20记录+8192；负diagonal causal拒绝 |
| §5 寄存器P直接供第二MMA | step4c_register_p_mma | 原生PTX mma.sync m16n8k16，P不经shared/global，56记录 |
| §4/5 全部FA2手法组合 | step4d_register_p_async | Q寄存器+cp.async双缓冲+寄存器P+FP32状态，56记录+8192 |
| §6 TMA/WGMMA | step5a_hopper_tma | SM90a编译，目标硬件runner带--verify |
| §6 warp specialization/setmaxnreg/named barrier | step5b_hopper_cooperative | SM90a编译，真实collective |
| §6 ping-pong | step5c_hopper_pingpong | SM90a编译 |
| §7 FP8 layout conformance | step6_hopper_fp8/runner、V transpose | SM90a编译；布局转换实机 |
| §7 incoherent processing、per-row scale | step6_hopper_fp8/operator + recipe_native | Q/K两侧一致Hadamard，18配方实机cos≥.999；逐行scale接入真实WGMMA，SM90a编译 |
| §8 tcgen05/TMEM全异步MMA | step7a_blackwell_tmem | SM100a编译，TMEM独立correction warpgroup |
| §8 10–25%软件exp、条件rescale、LPT/head swizzle组合 | step7e_blackwell_integrated | 在真实TMEM softmax/correction/scheduler中修改并SM100a编译；独立数学验证另在step7b |
| §8 软件exp独立比较 | step7b_partial_exp_lpt | 64实机记录，设备最大相对误差7.4879e-5；10/25/100比例完整保留 |
| §8 原生2-CTA MMA | step7d_native_two_sm | 原生2SM MLA collective；普通独立K/V经C=[K,V,0]嵌入，regular-sm100a.so编译；6组嵌入等价实机，原生不运行 |
| 教学比较：双CTA split-K | step7c_twocta_deterministic | 实机确定性merge；明确不同于原生2SM MMA |
| §8 backward减少dQ原子 | step8b_backward_pairkeys | 实机FP64 autograd；相邻key合一次dQ更新 |
| §8 backward真实两CTA合作减少dQ原子 | step8d_cluster_pairkeys | SM100a编译，cluster distributed shared合并再单次dQ atomic；不同于tcgen05 GEMM |
| §8 backward确定性模式 | step8c_backward_deterministic | 实机固定顺序无原子，与FP64 autograd对照且重复逐位一致 |
| 反向基线 | step8a_backward_atomic | 实机，36反向记录含三阶段 |
| §11 FP16/BF16、非幂次、causal边界、GQA、varlen、determinism | validation/validate_edges/register_p/full8192 | 基础360条记录含容量拒绝、寄存器112条、边界70条、8192全输出14条 |
| 硬件DRAM/MUFU/Tensor利用率 | 受宿主机权限限制 | ncu ERR_NVGPUCTRPERM，不伪造计数器；原始Event计时完整保留 |

文档修正：只给Q乘正交矩阵不保持QK，必须Q/K同旋转。这里V不旋转，因此O不需要反变换。另“decode N=1”容易混淆本目录符号：M是query长度，decode是M=1、N可为长KV cache。

全部单卡方法均保留真实实现，包括慢于上一步的online/warp与资源受限路径。代码依赖共享在common/vendor，阶段入口独立。原始调研README未改；SOURCE给出NVIDIA4.2.0来源和许可证。
