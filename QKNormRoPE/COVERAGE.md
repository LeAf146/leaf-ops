# QKNormRoPE 优化项对应

| 文档优化 | 独立阶段 | 当前验证 |
|---|---|---|
| 物化split、Q/K norm、Q/K rope五kernel | step0_split_five | 编译运行144组 |
| 合并norm/rope两kernel | step1_merged_two | 编译运行144组 |
| block/head单kernel | step2_block_fused | 编译运行144组 |
| warp/head、64bit load/store、五步shuffle | step3_warp_head | 编译运行144组，按相同FP32归约树对拍 |
| packed QKV与[q,gate,k,v]、stride、head-major输出、paged cache | step4_layout_cache | 编译运行含GQA、FP8/FP16/输入dtype cache |
| grid两种顺序、多warp/head block | step5_grid_tuning | 112组严格基线扫描通过 |
| SM90 PDL producer/dependent consumer | step6_sm90_pdl | SM90a编译通过，SM89不运行 |
| NeoX/GPTJ编译期特化、partial rotary | step7_variants | 已实现运行 |
| Gemma gain+1、d64/128/256两级规约 | step7_variants | 已实现运行 |
| YaRN/LongRoPE、mRoPE contiguous/interleaved GPU cache | step7_variants/cache.cu | 54组独立公式检查通过 |
| 与拆分版逐位/ULP一致 | validate_variants.py | 72组<=2ULP，具体bitdiff保留 |
| 向上QKV投影GEMM epilogue融合 | step8_projection_epilogue | 6组正确性与链路计时 |
| 向下attention prologue、Q/K shared直接供MMA | step9_attention_prologue | 16组causal/GQA/d64/128/256正确性与链路计时 |
| torch.compile融合机会对照 | step10_compile_comparison | 10组实际编译执行，记录BF16数值差异，不宣称bitexact |

教程中的部分断言不是硬约束：256维每lane8元素并非物理上装不下；这里按教程实现两warp/head两级规约以展现路径。`m>>=1`与`m/=2`对正整数都能结束，不应将后者描述为死循环。partial rotary未旋转维仍做一次norm，只跳过旋转；不能原样透传未norm输入。

全部阶段输出Q、K、V（V不norm/rotate）；paged无效slot跳过，不写越界，7阶段非法page/slot检查通过。整批packed原地84组检查通过。普通/高级融合四项纯CUDA sanitizer均零错误。高级硬件未运行明确记录，不将编译当运行。完整远程->本地同步与SHA256由根目录脚本记录。
