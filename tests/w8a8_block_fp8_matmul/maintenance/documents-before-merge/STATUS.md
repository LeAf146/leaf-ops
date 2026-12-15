# FP8 GEMM 完成状态

19个独立stage已完成实现、构建与对应验证范围的验收。所有当前SM89可运行阶段已实机；SM90/SM100专属路径仅交叉编译，不宣称目标运行正确或性能达标。

实机最终结果：基础矩阵7阶段162条，量化/E8M0/随机/Hadamard134条，NVFP4两级scale10条，上游三融合24条、融合旋转12条、FP8输出+bias+随机舍入10条、decode10条、epilogue54条；匹配性能90条、完整量化+GEMM pipeline16条。strict mismatch与数值界限均保留。全四项安全检查包含decode与NVFP4解码均零错误、零warnings。

架构编译：SM90 groupwise WGMMA/TMA及四TMA布局；SM100 groupwise、MXFP8、NVFP4及真实两级NVFP4 native interface全部成功。record_evidence生成目标机器码摘要和二进制SHA，不当作实机证据。verify_arch.sh在当前SM89明确打印NOT_EXECUTED。

结果保留全部回退候选。RECOMMENDATION中选型依据相同量化语义的实测；大prefill时cuBLAS基线可更快，不会因名称“最终”就推荐最后stage。当前完成后立即通过根sync_operator完整同步并核验SHA256，具体文件数见根同步验证记录。整体目标最后还需五算子总审查。
