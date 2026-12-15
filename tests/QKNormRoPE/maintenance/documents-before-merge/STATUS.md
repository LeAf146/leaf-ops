# QKNormRoPE 当前验收状态

已实现11个独立阶段step0..10。可运行基础阶段7个各144组，整批packed inplace84组、拆分基线ULP72组、模型cache54组、grid/warps112组、延迟98组、上下游融合22组、编译器对照10组。普通+高级融合四项纯CUDA sanitizer均零错误。

PDL producer/dependent consumer SM90a交叉编译通过；RTX4090不运行，validate_pdl.py明确输出未执行。所有阶段已有ANALYSIS，COVERAGE与IMPLEMENTATION说明模型语义和编译对照的数值差异。

step8 packed V偏移修复已重建并复跑fusion通过，7阶段invalid页/slot跳过检查通过。最终默认分派smoke与普通接口回归通过。逐阶段分析已生成，全部远程成果将由根目录sync_operator脚本同步并核验SHA256。当前整体还有FlashAttention与FP8 GEMM未开发完成。不得调用子代理，继续串行。
