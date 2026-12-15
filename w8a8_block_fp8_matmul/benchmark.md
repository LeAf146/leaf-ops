# W8A8 block FP8 GEMM：逐阶段 benchmark 与评分

现有纯 GEMM 数据可按量化契约形成三个独立主组；量化、上游融合、旋转和输出量化为不同任务，只报告已有自身延迟，不制造加速比。

## 计分规则与阅读约定

本报告只使用仓库已有实测结果，不补测、不估算缺失性能。实机为 RTX 4090 / SM89；SM90/SM100 专属主路径仅交叉编译时记为 N/A。GPU kernel / kernel 链在 CUDA Graph 内以 CUDA Event 计时，固定输入反复执行，代表热输入条件，不代表冷显存或整模型吞吐。一般为 5 次预热、10 次有效样本；具体计时边界以各分组链接的脚本为准。

公式：`speedup = baseline median_ms / current median_ms`；`score = 100 * speedup`。基线为 1.000× / 100.0 分。主组对每个配置等权，汇总 `exp(mean(log(speedup)))`，再乘 100 得分；不平均各行已四舍五入的数字。时间转为 μs，保留 3 位；比率 3 位；分数 1 位。胜出数按未舍入比率严格大于 1 判断；相等不计胜出。最差/最好均指逐配置加速比。

每组固定测试交集、配置键和基线；不同组的汇总分不做跨任务排名。N/A 表示缺少等价基线、未执行或配置不支持，不是零分。只统计有计时的成功记录；正确性通过不等于完成性能对比。样本存在波动，微秒级差异尤其应谨慎；本报告不由单轮样本推断统计显著性。原始 `samples_ms` 保留在相对链接的数据文件中，本文保留记录的中位数，不改用最小值或挑选更快历史记录。

工具与环境：[validation.py](<../tests/w8a8_block_fp8_matmul/validation.py>)、[benchmark_matched.py](<../tests/w8a8_block_fp8_matmul/benchmark_matched.py>)、[项目环境说明](<../README.md>)。

## 全阶段总览

| 阶段 | 计时与评分状态 |
| --- | --- |
| step00_dequant_bf16 | 匹配主组；按自身 mode 对 step00，同配置计算。 [阶段分析](<step00_dequant_bf16/ANALYSIS.md>) |
| step01_fp8_tensor | 匹配主组；按自身 mode 对 step00，同配置计算。 [阶段分析](<step01_fp8_tensor/ANALYSIS.md>) |
| step02_token_channel | 匹配主组；按自身 mode 对 step00，同配置计算。 [阶段分析](<step02_token_channel/ANALYSIS.md>) |
| step03_block_promotion | 匹配主组；按自身 mode 对 step00，同配置计算。 [阶段分析](<step03_block_promotion/ANALYSIS.md>) |
| step04_persistent | 匹配主组；按自身 mode 对 step00，同配置计算。 [阶段分析](<step04_persistent/ANALYSIS.md>) |
| step05_l2_swizzle | 匹配主组；按自身 mode 对 step00，同配置计算。 [阶段分析](<step05_l2_swizzle/ANALYSIS.md>) |
| step06_quant_precision | 130 条组件计时；缺等价参考链，分数 N/A；额外4条仅正确性。 [阶段分析](<step06_quant_precision/ANALYSIS.md>) |
| step07_nvfp4 | 10 条 NVFP4 编码计时，无同契约基线，N/A；解码只有正确性。 [阶段分析](<step07_nvfp4/ANALYSIS.md>) |
| step08_upstream_fusions | 24 条融合上游计时及8条pipeline；无未融合链，N/A。 [阶段分析](<step08_upstream_fusions/ANALYSIS.md>) |
| step09_async_pipeline | 匹配主组；按自身 mode 对 step00，同配置计算。 [阶段分析](<step09_async_pipeline/ANALYSIS.md>) |
| step10_hopper_tma_wgmma | 目标 GPU 未运行；延迟 / 比率 / 分数 N/A，交叉编译不替代 benchmark。 [阶段分析](<step10_hopper_tma_wgmma/ANALYSIS.md>) |
| step11_blackwell_groupwise | 目标 GPU 未运行；延迟 / 比率 / 分数 N/A，交叉编译不替代 benchmark。 [阶段分析](<step11_blackwell_groupwise/ANALYSIS.md>) |
| step12_blackwell_mxfp8 | 目标 GPU 未运行；延迟 / 比率 / 分数 N/A，交叉编译不替代 benchmark。 [阶段分析](<step12_blackwell_mxfp8/ANALYSIS.md>) |
| step13_blackwell_nvfp4 | 目标 GPU 未运行；延迟 / 比率 / 分数 N/A，交叉编译不替代 benchmark。 [阶段分析](<step13_blackwell_nvfp4/ANALYSIS.md>) |
| step14_nvfp4_twolevel_native | 目标 GPU 未运行；延迟 / 比率 / 分数 N/A，交叉编译不替代 benchmark。 [阶段分析](<step14_nvfp4_twolevel_native/ANALYSIS.md>) |
| step15_fused_rotation | 12 条旋转融合计时及8条pipeline；无同旋转未融合链，N/A。 [阶段分析](<step15_fused_rotation/ANALYSIS.md>) |
| step16_fp8_output_bias_stochastic | 10 条带bias与FP8输出计时；无同输出参考链，N/A。 [阶段分析](<step16_fp8_output_bias_stochastic/ANALYSIS.md>) |
| step17_decode_weight_reuse | 专用 benchmark 4条均匹配基线；另10条decode验证有2条匹配，8条N/A；两次运行不混合汇总。 [阶段分析](<step17_decode_weight_reuse/ANALYSIS.md>) |
| step18_hopper_four_tma | 目标 GPU 未运行；延迟 / 比率 / 分数 N/A，交叉编译不替代 benchmark。 [阶段分析](<step18_hopper_four_tma/ANALYSIS.md>) |

## A. 纯 GEMM：90 条匹配记录，按 mode 分组

来源：[gemm-matched-timings.json](<../tests/w8a8_block_fp8_matmul/results/gemm-matched-timings.json>)；[benchmark_matched.py](<../tests/w8a8_block_fp8_matmul/benchmark_matched.py>)。所有输入已量化为 E4M3，计时不含原始浮点输入量化；输出 dtype 为表中 dtype。step00 包含 A/B 反量化到 BF16、cuBLAS GEMM 和输出转换；FP8 路径与 BF16 中间舍入有数值差异，按既有误差验收解释，不能声称逐位一致。

每个 mode 固定共同交集均为 **10 配置**：FP16/BF16 × (M,N,K)={(1,128,1024),(8,576,1024),(128,1024,1024),(1024,1024,1024),(4096,1024,1024)}；scale 使用 pow2=False。配置键严格含 dtype、mode、M、N、K。mode0=per-tensor，mode1=per-token/channel，mode2=A 1×128 / B 128×128 block scale；三者量化契约不同，不合并评分，也不把 step02/03 的比率称作“相对上一阶段”。
### mode0：per-tensor

基线固定同 mode 的 step00；所有实现覆盖相同10配置。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step00_dequant_bf16 | 10 | 1.000 | 100.0 | 1.000 | 1.000 | 0/10 |
| step01_fp8_tensor | 10 | 0.894 | 89.4 | 0.470 | 1.667 | 4/10 |


| stage | dtype | mode | M | N | K | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step00_dequant_bf16 | bfloat16 | 0 | 1 | 128 | 1024 | 7.168 | 7.168 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 0 | 8 | 576 | 1024 | 12.288 | 12.288 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 0 | 128 | 1024 | 1024 | 14.336 | 14.336 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 0 | 1024 | 1024 | 1024 | 30.464 | 30.464 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 0 | 4096 | 1024 | 1024 | 87.040 | 87.040 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 0 | 1 | 128 | 1024 | 7.168 | 7.168 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 0 | 8 | 576 | 1024 | 12.288 | 12.288 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 0 | 128 | 1024 | 1024 | 15.360 | 15.360 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 0 | 1024 | 1024 | 1024 | 30.720 | 30.720 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 0 | 4096 | 1024 | 1024 | 87.040 | 87.040 | 1.000 | 100.0 |
| step01_fp8_tensor | bfloat16 | 0 | 1 | 128 | 1024 | 7.168 | 7.168 | 1.000 | 100.0 |
| step01_fp8_tensor | bfloat16 | 0 | 8 | 576 | 1024 | 12.288 | 8.192 | 1.500 | 150.0 |
| step01_fp8_tensor | bfloat16 | 0 | 128 | 1024 | 1024 | 14.336 | 9.312 | 1.540 | 154.0 |
| step01_fp8_tensor | bfloat16 | 0 | 1024 | 1024 | 1024 | 30.464 | 57.248 | 0.532 | 53.2 |
| step01_fp8_tensor | bfloat16 | 0 | 4096 | 1024 | 1024 | 87.040 | 185.248 | 0.470 | 47.0 |
| step01_fp8_tensor | float16 | 0 | 1 | 128 | 1024 | 7.168 | 8.032 | 0.892 | 89.2 |
| step01_fp8_tensor | float16 | 0 | 8 | 576 | 1024 | 12.288 | 8.192 | 1.500 | 150.0 |
| step01_fp8_tensor | float16 | 0 | 128 | 1024 | 1024 | 15.360 | 9.216 | 1.667 | 166.7 |
| step01_fp8_tensor | float16 | 0 | 1024 | 1024 | 1024 | 30.720 | 57.344 | 0.536 | 53.6 |
| step01_fp8_tensor | float16 | 0 | 4096 | 1024 | 1024 | 87.040 | 183.648 | 0.474 | 47.4 |

### mode1：per-token/channel

基线固定同 mode 的 step00；所有实现覆盖相同10配置。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step00_dequant_bf16 | 10 | 1.000 | 100.0 | 1.000 | 1.000 | 0/10 |
| step02_token_channel | 10 | 0.886 | 88.6 | 0.478 | 1.556 | 4/10 |


| stage | dtype | mode | M | N | K | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step00_dequant_bf16 | bfloat16 | 1 | 1 | 128 | 1024 | 7.168 | 7.168 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 1 | 8 | 576 | 1024 | 12.288 | 12.288 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 1 | 128 | 1024 | 1024 | 14.336 | 14.336 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 1 | 1024 | 1024 | 1024 | 30.720 | 30.720 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 1 | 4096 | 1024 | 1024 | 88.064 | 88.064 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 1 | 1 | 128 | 1024 | 8.192 | 8.192 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 1 | 8 | 576 | 1024 | 12.288 | 12.288 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 1 | 128 | 1024 | 1024 | 14.336 | 14.336 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 1 | 1024 | 1024 | 1024 | 30.720 | 30.720 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 1 | 4096 | 1024 | 1024 | 88.064 | 88.064 | 1.000 | 100.0 |
| step02_token_channel | bfloat16 | 1 | 1 | 128 | 1024 | 7.168 | 8.000 | 0.896 | 89.6 |
| step02_token_channel | bfloat16 | 1 | 8 | 576 | 1024 | 12.288 | 8.192 | 1.500 | 150.0 |
| step02_token_channel | bfloat16 | 1 | 128 | 1024 | 1024 | 14.336 | 9.216 | 1.556 | 155.6 |
| step02_token_channel | bfloat16 | 1 | 1024 | 1024 | 1024 | 30.720 | 56.320 | 0.545 | 54.5 |
| step02_token_channel | bfloat16 | 1 | 4096 | 1024 | 1024 | 88.064 | 184.320 | 0.478 | 47.8 |
| step02_token_channel | float16 | 1 | 1 | 128 | 1024 | 8.192 | 8.192 | 1.000 | 100.0 |
| step02_token_channel | float16 | 1 | 8 | 576 | 1024 | 12.288 | 8.192 | 1.500 | 150.0 |
| step02_token_channel | float16 | 1 | 128 | 1024 | 1024 | 14.336 | 10.208 | 1.404 | 140.4 |
| step02_token_channel | float16 | 1 | 1024 | 1024 | 1024 | 30.720 | 57.184 | 0.537 | 53.7 |
| step02_token_channel | float16 | 1 | 4096 | 1024 | 1024 | 88.064 | 182.272 | 0.483 | 48.3 |

### mode2：block128

基线固定同 mode 的 step00；所有实现覆盖相同10配置。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step00_dequant_bf16 | 10 | 1.000 | 100.0 | 1.000 | 1.000 | 0/10 |
| step03_block_promotion | 10 | 0.789 | 78.9 | 0.468 | 1.228 | 5/10 |
| step04_persistent | 10 | 0.680 | 68.0 | 0.296 | 1.221 | 5/10 |
| step05_l2_swizzle | 10 | 0.646 | 64.6 | 0.277 | 1.171 | 4/10 |
| step09_async_pipeline | 10 | 0.782 | 78.2 | 0.329 | 1.500 | 5/10 |


| stage | dtype | mode | M | N | K | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step00_dequant_bf16 | bfloat16 | 2 | 1 | 128 | 1024 | 7.168 | 7.168 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 12.288 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 2 | 128 | 1024 | 1024 | 15.360 | 15.360 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 2 | 1024 | 1024 | 1024 | 30.720 | 30.720 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 2 | 4096 | 1024 | 1024 | 89.088 | 89.088 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 2 | 1 | 128 | 1024 | 10.240 | 10.240 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 2 | 8 | 576 | 1024 | 12.288 | 12.288 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 2 | 128 | 1024 | 1024 | 15.360 | 15.360 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 2 | 1024 | 1024 | 1024 | 30.720 | 30.720 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 2 | 4096 | 1024 | 1024 | 89.024 | 89.024 | 1.000 | 100.0 |
| step03_block_promotion | bfloat16 | 2 | 1 | 128 | 1024 | 7.168 | 9.280 | 0.772 | 77.2 |
| step03_block_promotion | bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 10.368 | 1.185 | 118.5 |
| step03_block_promotion | bfloat16 | 2 | 128 | 1024 | 1024 | 15.360 | 12.512 | 1.228 | 122.8 |
| step03_block_promotion | bfloat16 | 2 | 1024 | 1024 | 1024 | 30.720 | 60.160 | 0.511 | 51.1 |
| step03_block_promotion | bfloat16 | 2 | 4096 | 1024 | 1024 | 89.088 | 190.368 | 0.468 | 46.8 |
| step03_block_promotion | float16 | 2 | 1 | 128 | 1024 | 10.240 | 10.112 | 1.013 | 101.3 |
| step03_block_promotion | float16 | 2 | 8 | 576 | 1024 | 12.288 | 10.240 | 1.200 | 120.0 |
| step03_block_promotion | float16 | 2 | 128 | 1024 | 1024 | 15.360 | 13.056 | 1.176 | 117.6 |
| step03_block_promotion | float16 | 2 | 1024 | 1024 | 1024 | 30.720 | 59.392 | 0.517 | 51.7 |
| step03_block_promotion | float16 | 2 | 4096 | 1024 | 1024 | 89.024 | 188.192 | 0.473 | 47.3 |
| step04_persistent | bfloat16 | 2 | 1 | 128 | 1024 | 7.168 | 10.048 | 0.713 | 71.3 |
| step04_persistent | bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 10.240 | 1.200 | 120.0 |
| step04_persistent | bfloat16 | 2 | 128 | 1024 | 1024 | 15.360 | 12.640 | 1.215 | 121.5 |
| step04_persistent | bfloat16 | 2 | 1024 | 1024 | 1024 | 30.720 | 77.568 | 0.396 | 39.6 |
| step04_persistent | bfloat16 | 2 | 4096 | 1024 | 1024 | 89.088 | 301.056 | 0.296 | 29.6 |
| step04_persistent | float16 | 2 | 1 | 128 | 1024 | 10.240 | 10.112 | 1.013 | 101.3 |
| step04_persistent | float16 | 2 | 8 | 576 | 1024 | 12.288 | 10.240 | 1.200 | 120.0 |
| step04_persistent | float16 | 2 | 128 | 1024 | 1024 | 15.360 | 12.576 | 1.221 | 122.1 |
| step04_persistent | float16 | 2 | 1024 | 1024 | 1024 | 30.720 | 77.824 | 0.395 | 39.5 |
| step04_persistent | float16 | 2 | 4096 | 1024 | 1024 | 89.024 | 301.056 | 0.296 | 29.6 |
| step05_l2_swizzle | bfloat16 | 2 | 1 | 128 | 1024 | 7.168 | 10.240 | 0.700 | 70.0 |
| step05_l2_swizzle | bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 11.008 | 1.116 | 111.6 |
| step05_l2_swizzle | bfloat16 | 2 | 128 | 1024 | 1024 | 15.360 | 13.408 | 1.146 | 114.6 |
| step05_l2_swizzle | bfloat16 | 2 | 1024 | 1024 | 1024 | 30.720 | 82.688 | 0.372 | 37.2 |
| step05_l2_swizzle | bfloat16 | 2 | 4096 | 1024 | 1024 | 89.088 | 320.768 | 0.278 | 27.8 |
| step05_l2_swizzle | float16 | 2 | 1 | 128 | 1024 | 10.240 | 10.240 | 1.000 | 100.0 |
| step05_l2_swizzle | float16 | 2 | 8 | 576 | 1024 | 12.288 | 10.496 | 1.171 | 117.1 |
| step05_l2_swizzle | float16 | 2 | 128 | 1024 | 1024 | 15.360 | 13.568 | 1.132 | 113.2 |
| step05_l2_swizzle | float16 | 2 | 1024 | 1024 | 1024 | 30.720 | 82.752 | 0.371 | 37.1 |
| step05_l2_swizzle | float16 | 2 | 4096 | 1024 | 1024 | 89.024 | 321.408 | 0.277 | 27.7 |
| step09_async_pipeline | bfloat16 | 2 | 1 | 128 | 1024 | 7.168 | 8.192 | 0.875 | 87.5 |
| step09_async_pipeline | bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 8.192 | 1.500 | 150.0 |
| step09_async_pipeline | bfloat16 | 2 | 128 | 1024 | 1024 | 15.360 | 11.968 | 1.283 | 128.3 |
| step09_async_pipeline | bfloat16 | 2 | 1024 | 1024 | 1024 | 30.720 | 69.472 | 0.442 | 44.2 |
| step09_async_pipeline | bfloat16 | 2 | 4096 | 1024 | 1024 | 89.088 | 267.968 | 0.332 | 33.2 |
| step09_async_pipeline | float16 | 2 | 1 | 128 | 1024 | 10.240 | 8.192 | 1.250 | 125.0 |
| step09_async_pipeline | float16 | 2 | 8 | 576 | 1024 | 12.288 | 8.224 | 1.494 | 149.4 |
| step09_async_pipeline | float16 | 2 | 128 | 1024 | 1024 | 15.360 | 12.032 | 1.277 | 127.7 |
| step09_async_pipeline | float16 | 2 | 1024 | 1024 | 1024 | 30.720 | 69.472 | 0.442 | 44.2 |
| step09_async_pipeline | float16 | 2 | 4096 | 1024 | 1024 | 89.024 | 270.240 | 0.329 | 32.9 |

### 小 M 与大 M 的敏感性

以下仍取同一主数据，不新增样本；小 M={1,8}共4配置，中 M={128}共2配置，大 M={1024,4096}共4配置。应联合阅读，不能以总体分掩盖 prefill 退步。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step01_fp8_tensor / 小M | 4 | 1.190 | 119.0 | 0.892 | 1.500 | 2/4 |
| step01_fp8_tensor / 中M | 2 | 1.602 | 160.2 | 1.540 | 1.667 | 2/2 |
| step01_fp8_tensor / 大M | 4 | 0.502 | 50.2 | 0.470 | 0.536 | 0/4 |
| step02_token_channel / 小M | 4 | 1.192 | 119.2 | 0.896 | 1.500 | 2/4 |
| step02_token_channel / 中M | 2 | 1.478 | 147.8 | 1.404 | 1.556 | 2/2 |
| step02_token_channel / 大M | 4 | 0.510 | 51.0 | 0.478 | 0.545 | 0/4 |
| step03_block_promotion / 小M | 4 | 1.027 | 102.7 | 0.772 | 1.200 | 3/4 |
| step03_block_promotion / 中M | 2 | 1.202 | 120.2 | 1.176 | 1.228 | 2/2 |
| step03_block_promotion / 大M | 4 | 0.492 | 49.2 | 0.468 | 0.517 | 0/4 |
| step04_persistent / 小M | 4 | 1.010 | 101.0 | 0.713 | 1.200 | 3/4 |
| step04_persistent / 中M | 2 | 1.218 | 121.8 | 1.215 | 1.221 | 2/2 |
| step04_persistent / 大M | 4 | 0.342 | 34.2 | 0.296 | 0.396 | 0/4 |
| step05_l2_swizzle / 小M | 4 | 0.978 | 97.8 | 0.700 | 1.171 | 2/4 |
| step05_l2_swizzle / 中M | 2 | 1.139 | 113.9 | 1.132 | 1.146 | 2/2 |
| step05_l2_swizzle / 大M | 4 | 0.321 | 32.1 | 0.277 | 0.372 | 0/4 |
| step09_async_pipeline / 小M | 4 | 1.251 | 125.1 | 0.875 | 1.500 | 3/4 |
| step09_async_pipeline / 中M | 2 | 1.280 | 128.0 | 1.277 | 1.283 | 2/2 |
| step09_async_pipeline / 大M | 4 | 0.383 | 38.3 | 0.329 | 0.442 | 0/4 |

## B. decode 权重复用 step17

专用 benchmark 来源 [gemm-timings.json](<../tests/w8a8_block_fp8_matmul/results/gemm-timings.json>) 中 step17 的4条；脚本 [benchmark.py](<../tests/w8a8_block_fp8_matmul/benchmark.py>)。固定 mode2、pow2=False；FP16/BF16 × M1/N128/K1024、M8/N576/K1024，共 **4/4** 严格匹配主数据 step00。基线与当前来自不同计时运行，仍只作历史中位数之比。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step17 专用4配置 | 4 | 0.769 | 76.9 | 0.600 | 1.135 | 1/4 |


| dtype | mode | M | N | K | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bfloat16 | 2 | 1 | 128 | 1024 | 7.168 | 8.384 | 0.855 | 85.5 |
| bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 20.480 | 0.600 | 60.0 |
| float16 | 2 | 1 | 128 | 1024 | 10.240 | 9.024 | 1.135 | 113.5 |
| float16 | 2 | 8 | 576 | 1024 | 12.288 | 20.480 | 0.600 | 60.0 |

额外 [decode-validation.json](<../tests/w8a8_block_fp8_matmul/results/decode-validation.json>) 10 条来源 [validate_decode.py](<../tests/w8a8_block_fp8_matmul/validate_decode.py>)；仅 M8/N576/K1024 × 两dtype匹配，覆盖 **2/10**，余8条N/A。重复形状来自另一次运行，不择优、不混进上面4配置汇总。

| dtype | M | N | K | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bfloat16 | 1 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| bfloat16 | 1 | 576 | 257 | N/A | 5.856 | N/A | N/A |
| bfloat16 | 7 | 129 | 127 | N/A | 5.120 | N/A | N/A |
| bfloat16 | 8 | 576 | 1024 | 12.288 | 20.480 | 0.600 | 60.0 |
| bfloat16 | 8 | 4096 | 4096 | N/A | 91.136 | N/A | N/A |
| float16 | 1 | 1 | 1 | N/A | 3.424 | N/A | N/A |
| float16 | 1 | 576 | 257 | N/A | 5.120 | N/A | N/A |
| float16 | 7 | 129 | 127 | N/A | 5.856 | N/A | N/A |
| float16 | 8 | 576 | 1024 | 12.288 | 20.480 | 0.600 | 60.0 |
| float16 | 8 | 4096 | 4096 | N/A | 91.808 | N/A | N/A |

## C. 有自身计时、无等价基线的完整附表

这些表加速比和分数统一 N/A。不同 mode、是否旋转、输出FP8/FP4、随机舍入不能互作等价基线。正确性指标在原始数据中保留，不能凭耗时认为精度相同。
### step06：量化与旋转

134条中120条quant、10条rotation有计时；另1条stochastic_expectation与3条paired_gemm只验证正确性。E8M0 upcast没有独立计时；quant表中的pow2=1不代表单独upcast速度。

来源：[quant-precision-validation.json](<../tests/w8a8_block_fp8_matmul/results/quant-precision-validation.json>)；[validate_quant.py](<../tests/w8a8_block_fp8_matmul/validate_quant.py>)。

| kind | dtype | rows | K | mode | is_b | pow2 | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| quant | bfloat16 | 1 | 1 | 0 | 0 | 0 | N/A | 4.864 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 0 | 0 | 1 | N/A | 4.224 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 0 | 1 | 0 | N/A | 4.192 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 0 | 1 | 1 | N/A | 4.128 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 1 | 0 | 0 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 1 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 1 | 1 | 0 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 1 | 1 | 1 | N/A | 4.768 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 2 | 0 | 0 | N/A | 4.160 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 2 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 2 | 1 | 0 | N/A | 4.288 | N/A | N/A |
| quant | bfloat16 | 1 | 1 | 2 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| rotation | bfloat16 | 1 | 1 | — | — | — | N/A | 4.128 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 0 | 0 | 0 | N/A | 5.120 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 0 | 0 | 1 | N/A | 5.120 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 0 | 1 | 0 | N/A | 5.120 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 0 | 1 | 1 | N/A | 5.120 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 1 | 0 | 0 | N/A | 4.384 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 1 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 1 | 1 | 0 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 1 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 2 | 0 | 0 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 2 | 0 | 1 | N/A | 4.192 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 2 | 1 | 0 | N/A | 5.120 | N/A | N/A |
| quant | bfloat16 | 7 | 127 | 2 | 1 | 1 | N/A | 5.120 | N/A | N/A |
| rotation | bfloat16 | 7 | 127 | — | — | — | N/A | 4.288 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 0 | 0 | 0 | N/A | 10.240 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 0 | 0 | 1 | N/A | 10.240 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 0 | 1 | 0 | N/A | 10.240 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 0 | 1 | 1 | N/A | 10.240 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 1 | 0 | 0 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 1 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 1 | 1 | 0 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 1 | 1 | 1 | N/A | 4.160 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 2 | 0 | 0 | N/A | 4.384 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 2 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 2 | 1 | 0 | N/A | 7.168 | N/A | N/A |
| quant | bfloat16 | 17 | 129 | 2 | 1 | 1 | N/A | 7.168 | N/A | N/A |
| rotation | bfloat16 | 17 | 129 | — | — | — | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 0 | 0 | 0 | N/A | 66.560 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 0 | 0 | 1 | N/A | 66.560 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 0 | 1 | 0 | N/A | 66.528 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 0 | 1 | 1 | N/A | 66.560 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 1 | 0 | 0 | N/A | 5.056 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 1 | 0 | 1 | N/A | 5.024 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 1 | 1 | 0 | N/A | 4.768 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 1 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 2 | 0 | 0 | N/A | 4.224 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 2 | 0 | 1 | N/A | 4.832 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 2 | 1 | 0 | N/A | 29.696 | N/A | N/A |
| quant | bfloat16 | 129 | 257 | 2 | 1 | 1 | N/A | 29.696 | N/A | N/A |
| rotation | bfloat16 | 129 | 257 | — | — | — | N/A | 5.120 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 0 | 0 | 0 | N/A | 13.312 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 0 | 0 | 1 | N/A | 13.312 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 0 | 1 | 0 | N/A | 13.312 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 0 | 1 | 1 | N/A | 13.312 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 1 | 0 | 0 | N/A | 13.312 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 1 | 0 | 1 | N/A | 13.312 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 1 | 1 | 0 | N/A | 13.312 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 1 | 1 | 1 | N/A | 13.312 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 2 | 0 | 0 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 2 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 2 | 1 | 0 | N/A | 4.064 | N/A | N/A |
| quant | bfloat16 | 1 | 8192 | 2 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| rotation | bfloat16 | 1 | 8192 | — | — | — | N/A | 4.064 | N/A | N/A |
| quant | float16 | 1 | 1 | 0 | 0 | 0 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 1 | 1 | 0 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 1 | 1 | 0 | 1 | 0 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 1 | 1 | 0 | 1 | 1 | N/A | 3.968 | N/A | N/A |
| quant | float16 | 1 | 1 | 1 | 0 | 0 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 1 | 1 | 1 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 1 | 1 | 1 | 1 | 0 | N/A | 3.872 | N/A | N/A |
| quant | float16 | 1 | 1 | 1 | 1 | 1 | N/A | 4.032 | N/A | N/A |
| quant | float16 | 1 | 1 | 2 | 0 | 0 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 1 | 1 | 2 | 0 | 1 | N/A | 4.032 | N/A | N/A |
| quant | float16 | 1 | 1 | 2 | 1 | 0 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 1 | 1 | 2 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| rotation | float16 | 1 | 1 | — | — | — | N/A | 4.000 | N/A | N/A |
| quant | float16 | 7 | 127 | 0 | 0 | 0 | N/A | 5.120 | N/A | N/A |
| quant | float16 | 7 | 127 | 0 | 0 | 1 | N/A | 5.152 | N/A | N/A |
| quant | float16 | 7 | 127 | 0 | 1 | 0 | N/A | 5.056 | N/A | N/A |
| quant | float16 | 7 | 127 | 0 | 1 | 1 | N/A | 5.120 | N/A | N/A |
| quant | float16 | 7 | 127 | 1 | 0 | 0 | N/A | 3.936 | N/A | N/A |
| quant | float16 | 7 | 127 | 1 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 7 | 127 | 1 | 1 | 0 | N/A | 4.032 | N/A | N/A |
| quant | float16 | 7 | 127 | 1 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 7 | 127 | 2 | 0 | 0 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 7 | 127 | 2 | 0 | 1 | N/A | 4.000 | N/A | N/A |
| quant | float16 | 7 | 127 | 2 | 1 | 0 | N/A | 5.120 | N/A | N/A |
| quant | float16 | 7 | 127 | 2 | 1 | 1 | N/A | 5.088 | N/A | N/A |
| rotation | float16 | 7 | 127 | — | — | — | N/A | 4.096 | N/A | N/A |
| quant | float16 | 17 | 129 | 0 | 0 | 0 | N/A | 10.240 | N/A | N/A |
| quant | float16 | 17 | 129 | 0 | 0 | 1 | N/A | 10.240 | N/A | N/A |
| quant | float16 | 17 | 129 | 0 | 1 | 0 | N/A | 10.240 | N/A | N/A |
| quant | float16 | 17 | 129 | 0 | 1 | 1 | N/A | 10.240 | N/A | N/A |
| quant | float16 | 17 | 129 | 1 | 0 | 0 | N/A | 4.032 | N/A | N/A |
| quant | float16 | 17 | 129 | 1 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 17 | 129 | 1 | 1 | 0 | N/A | 5.344 | N/A | N/A |
| quant | float16 | 17 | 129 | 1 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 17 | 129 | 2 | 0 | 0 | N/A | 5.120 | N/A | N/A |
| quant | float16 | 17 | 129 | 2 | 0 | 1 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 17 | 129 | 2 | 1 | 0 | N/A | 7.168 | N/A | N/A |
| quant | float16 | 17 | 129 | 2 | 1 | 1 | N/A | 7.168 | N/A | N/A |
| rotation | float16 | 17 | 129 | — | — | — | N/A | 3.872 | N/A | N/A |
| quant | float16 | 129 | 257 | 0 | 0 | 0 | N/A | 66.560 | N/A | N/A |
| quant | float16 | 129 | 257 | 0 | 0 | 1 | N/A | 66.560 | N/A | N/A |
| quant | float16 | 129 | 257 | 0 | 1 | 0 | N/A | 66.720 | N/A | N/A |
| quant | float16 | 129 | 257 | 0 | 1 | 1 | N/A | 66.592 | N/A | N/A |
| quant | float16 | 129 | 257 | 1 | 0 | 0 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 129 | 257 | 1 | 0 | 1 | N/A | 4.288 | N/A | N/A |
| quant | float16 | 129 | 257 | 1 | 1 | 0 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 129 | 257 | 1 | 1 | 1 | N/A | 4.320 | N/A | N/A |
| quant | float16 | 129 | 257 | 2 | 0 | 0 | N/A | 4.256 | N/A | N/A |
| quant | float16 | 129 | 257 | 2 | 0 | 1 | N/A | 5.120 | N/A | N/A |
| quant | float16 | 129 | 257 | 2 | 1 | 0 | N/A | 29.696 | N/A | N/A |
| quant | float16 | 129 | 257 | 2 | 1 | 1 | N/A | 29.696 | N/A | N/A |
| rotation | float16 | 129 | 257 | — | — | — | N/A | 5.120 | N/A | N/A |
| quant | float16 | 1 | 8192 | 0 | 0 | 0 | N/A | 13.312 | N/A | N/A |
| quant | float16 | 1 | 8192 | 0 | 0 | 1 | N/A | 13.312 | N/A | N/A |
| quant | float16 | 1 | 8192 | 0 | 1 | 0 | N/A | 13.312 | N/A | N/A |
| quant | float16 | 1 | 8192 | 0 | 1 | 1 | N/A | 13.312 | N/A | N/A |
| quant | float16 | 1 | 8192 | 1 | 0 | 0 | N/A | 13.312 | N/A | N/A |
| quant | float16 | 1 | 8192 | 1 | 0 | 1 | N/A | 13.312 | N/A | N/A |
| quant | float16 | 1 | 8192 | 1 | 1 | 0 | N/A | 13.312 | N/A | N/A |
| quant | float16 | 1 | 8192 | 1 | 1 | 1 | N/A | 13.312 | N/A | N/A |
| quant | float16 | 1 | 8192 | 2 | 0 | 0 | N/A | 4.096 | N/A | N/A |
| quant | float16 | 1 | 8192 | 2 | 0 | 1 | N/A | 3.936 | N/A | N/A |
| quant | float16 | 1 | 8192 | 2 | 1 | 0 | N/A | 3.968 | N/A | N/A |
| quant | float16 | 1 | 8192 | 2 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| rotation | float16 | 1 | 8192 | — | — | — | N/A | 4.064 | N/A | N/A |

### step07：NVFP4打包

10条只计quant_nvfp4编码；包含E2M1 packed、E4M3 block scale和FP32全局scale；解码不在计时内。

来源：[nvfp4-validation.json](<../tests/w8a8_block_fp8_matmul/results/nvfp4-validation.json>)；[validate_nvfp4.py](<../tests/w8a8_block_fp8_matmul/validate_nvfp4.py>)。

| dtype | rows | K | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- |
| bfloat16 | 1 | 1 | N/A | 5.024 | N/A | N/A |
| bfloat16 | 7 | 17 | N/A | 5.088 | N/A | N/A |
| bfloat16 | 17 | 129 | N/A | 5.792 | N/A | N/A |
| bfloat16 | 31 | 257 | N/A | 7.040 | N/A | N/A |
| bfloat16 | 128 | 1024 | N/A | 15.360 | N/A | N/A |
| float16 | 1 | 1 | N/A | 5.120 | N/A | N/A |
| float16 | 7 | 17 | N/A | 5.120 | N/A | N/A |
| float16 | 17 | 129 | N/A | 5.120 | N/A | N/A |
| float16 | 31 | 257 | N/A | 6.144 | N/A | N/A |
| float16 | 128 | 1024 | N/A | 15.296 | N/A | N/A |

### step08：上游融合量化

24条均计时：AddRMSNorm6、SiLU6、Attention12；Attention时间不含后续GEMM。AddRMSNorm计时含残差恢复（timing_includes_residual_restore=true），不得与不含恢复的链直接比。

来源：[upstream-fusion-validation.json](<../tests/w8a8_block_fp8_matmul/results/upstream-fusion-validation.json>)；[validate_fusions.py](<../tests/w8a8_block_fp8_matmul/validate_fusions.py>)。

| kind | dtype | M | N | D | causal | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AddRMSNorm | bfloat16 | 1 | — | 128 | — | N/A | 5.120 | N/A | N/A |
| SiLUAndMul | bfloat16 | 1 | — | 128 | — | N/A | 5.856 | N/A | N/A |
| AddRMSNorm | bfloat16 | 7 | — | 257 | — | N/A | 6.144 | N/A | N/A |
| SiLUAndMul | bfloat16 | 7 | — | 257 | — | N/A | 4.800 | N/A | N/A |
| AddRMSNorm | bfloat16 | 32 | — | 2048 | — | N/A | 7.968 | N/A | N/A |
| SiLUAndMul | bfloat16 | 32 | — | 2048 | — | N/A | 7.168 | N/A | N/A |
| Attention | bfloat16 | 1 | 17 | 128 | 0 | N/A | 11.168 | N/A | N/A |
| Attention | bfloat16 | 1 | 17 | 128 | 1 | N/A | 11.200 | N/A | N/A |
| Attention | bfloat16 | 7 | 31 | 128 | 0 | N/A | 17.408 | N/A | N/A |
| Attention | bfloat16 | 7 | 31 | 128 | 1 | N/A | 17.408 | N/A | N/A |
| Attention | bfloat16 | 17 | 7 | 256 | 0 | N/A | 6.208 | N/A | N/A |
| Attention | bfloat16 | 17 | 7 | 256 | 1 | N/A | 6.208 | N/A | N/A |
| AddRMSNorm | float16 | 1 | — | 128 | — | N/A | 4.096 | N/A | N/A |
| SiLUAndMul | float16 | 1 | — | 128 | — | N/A | 5.120 | N/A | N/A |
| AddRMSNorm | float16 | 7 | — | 257 | — | N/A | 6.048 | N/A | N/A |
| SiLUAndMul | float16 | 7 | — | 257 | — | N/A | 4.128 | N/A | N/A |
| AddRMSNorm | float16 | 32 | — | 2048 | — | N/A | 7.904 | N/A | N/A |
| SiLUAndMul | float16 | 32 | — | 2048 | — | N/A | 7.008 | N/A | N/A |
| Attention | float16 | 1 | 17 | 128 | 0 | N/A | 10.944 | N/A | N/A |
| Attention | float16 | 1 | 17 | 128 | 1 | N/A | 11.264 | N/A | N/A |
| Attention | float16 | 7 | 31 | 128 | 0 | N/A | 17.408 | N/A | N/A |
| Attention | float16 | 7 | 31 | 128 | 1 | N/A | 17.408 | N/A | N/A |
| Attention | float16 | 17 | 7 | 256 | 0 | N/A | 6.144 | N/A | N/A |
| Attention | float16 | 17 | 7 | 256 | 1 | N/A | 6.368 | N/A | N/A |

### step15：上游旋转融合量化

12条自身计时；需A/B一致变换。权重旋转/量化为计时外准备，不代表每次调用完整预处理成本。

来源：[fused-rotation-validation.json](<../tests/w8a8_block_fp8_matmul/results/fused-rotation-validation.json>)；[validate_fused_rotation.py](<../tests/w8a8_block_fp8_matmul/validate_fused_rotation.py>)。

| kind | dtype | M | K | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AddRMSNorm | bfloat16 | 1 | 128 | N/A | 5.024 | N/A | N/A |
| SiLUAndMul | bfloat16 | 1 | 128 | N/A | 5.120 | N/A | N/A |
| AddRMSNorm | bfloat16 | 7 | 257 | N/A | 6.144 | N/A | N/A |
| SiLUAndMul | bfloat16 | 7 | 257 | N/A | 5.408 | N/A | N/A |
| AddRMSNorm | bfloat16 | 32 | 2048 | N/A | 12.288 | N/A | N/A |
| SiLUAndMul | bfloat16 | 32 | 2048 | N/A | 12.288 | N/A | N/A |
| AddRMSNorm | float16 | 1 | 128 | N/A | 5.824 | N/A | N/A |
| SiLUAndMul | float16 | 1 | 128 | N/A | 5.376 | N/A | N/A |
| AddRMSNorm | float16 | 7 | 257 | N/A | 6.144 | N/A | N/A |
| SiLUAndMul | float16 | 7 | 257 | N/A | 4.960 | N/A | N/A |
| AddRMSNorm | float16 | 32 | 2048 | N/A | 13.056 | N/A | N/A |
| SiLUAndMul | float16 | 32 | 2048 | N/A | 12.000 | N/A | N/A |

### step16：bias与FP8输出

5shape×stochastic0/1=10条；输入mode2、BF16输出参考，实际输出FP8及scale；固定seed41。不能直接对普通BF16输出GEMM评分。

来源：[fp8-output-validation.json](<../tests/w8a8_block_fp8_matmul/results/fp8-output-validation.json>)；[validate_fp8_output.py](<../tests/w8a8_block_fp8_matmul/validate_fp8_output.py>)。

| M | N | K | stochastic | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 0 | N/A | 6.016 | N/A | N/A |
| 1 | 1 | 1 | 1 | N/A | 5.120 | N/A | N/A |
| 7 | 17 | 33 | 0 | N/A | 6.080 | N/A | N/A |
| 7 | 17 | 33 | 1 | N/A | 6.144 | N/A | N/A |
| 17 | 129 | 257 | 0 | N/A | 12.288 | N/A | N/A |
| 17 | 129 | 257 | 1 | N/A | 13.984 | N/A | N/A |
| 8 | 576 | 1024 | 0 | N/A | 22.272 | N/A | N/A |
| 8 | 576 | 1024 | 1 | N/A | 22.528 | N/A | N/A |
| 128 | 1024 | 1024 | 0 | N/A | 26.624 | N/A | N/A |
| 128 | 1024 | 1024 | 1 | N/A | 27.776 | N/A | N/A |

## D. 嵌套 pipeline：实际融合 chain，不是未融合对照

来源：[upstream-fusion-pipeline-timings.json](<../tests/w8a8_block_fp8_matmul/results/upstream-fusion-pipeline-timings.json>)；[benchmark_fusion_pipeline.py](<../tests/w8a8_block_fp8_matmul/benchmark_fusion_pipeline.py>)。step08、step15各8条，2 dtype×4配置，仅Norm/SiLU，无Attention pipeline。`quant_only_ms` 实际含上游Norm/SiLU（step15另含Hadamard）与量化，`gemm_only_ms` 为下游step03，`quant_plus_gemm_ms` 是二者串接的独立实测chain。**三列不能互除当融合加速比，也不能把分段中位数相加替代chain实测**。Norm路径残差恢复在被测call内；B预量化、step15权重旋转在计时外。

| stage | dtype | fusion | M | N | K | 上游融合 μs | GEMM μs | 实际chain μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step08_upstream_fusions | bfloat16 | AddRMSNorm | 1 | 128 | 128 | 5.248 | 4.192 | 6.848 | N/A | N/A |
| step08_upstream_fusions | bfloat16 | AddRMSNorm | 8 | 576 | 512 | 5.120 | 7.008 | 10.240 | N/A | N/A |
| step08_upstream_fusions | bfloat16 | SiLUAndMul | 128 | 1024 | 1024 | 5.120 | 12.544 | 16.352 | N/A | N/A |
| step08_upstream_fusions | bfloat16 | SiLUAndMul | 1024 | 1024 | 1024 | 6.144 | 59.392 | 64.320 | N/A | N/A |
| step08_upstream_fusions | float16 | AddRMSNorm | 1 | 128 | 128 | 5.120 | 5.824 | 6.144 | N/A | N/A |
| step08_upstream_fusions | float16 | AddRMSNorm | 8 | 576 | 512 | 5.120 | 7.168 | 10.240 | N/A | N/A |
| step08_upstream_fusions | float16 | SiLUAndMul | 128 | 1024 | 1024 | 5.120 | 12.448 | 16.160 | N/A | N/A |
| step08_upstream_fusions | float16 | SiLUAndMul | 1024 | 1024 | 1024 | 6.144 | 60.416 | 64.480 | N/A | N/A |
| step15_fused_rotation | bfloat16 | AddRMSNorm | 1 | 128 | 128 | 5.184 | 5.120 | 7.168 | N/A | N/A |
| step15_fused_rotation | bfloat16 | AddRMSNorm | 8 | 576 | 512 | 6.144 | 6.976 | 11.264 | N/A | N/A |
| step15_fused_rotation | bfloat16 | SiLUAndMul | 128 | 1024 | 1024 | 7.968 | 12.288 | 18.432 | N/A | N/A |
| step15_fused_rotation | bfloat16 | SiLUAndMul | 1024 | 1024 | 1024 | 13.152 | 60.416 | 70.656 | N/A | N/A |
| step15_fused_rotation | float16 | AddRMSNorm | 1 | 128 | 128 | 5.408 | 4.800 | 6.944 | N/A | N/A |
| step15_fused_rotation | float16 | AddRMSNorm | 8 | 576 | 512 | 6.144 | 7.168 | 11.264 | N/A | N/A |
| step15_fused_rotation | float16 | SiLUAndMul | 128 | 1024 | 1024 | 8.032 | 13.088 | 18.432 | N/A | N/A |
| step15_fused_rotation | float16 | SiLUAndMul | 1024 | 1024 | 1024 | 13.056 | 60.320 | 71.392 | N/A | N/A |

## E. 历史常规计时：保留而不混合排名

[gemm-timings.json](<../tests/w8a8_block_fp8_matmul/results/gemm-timings.json>) 除step17外另有72条常规计时；与90条匹配主数据是不同运行，不能择优拼接。为完整可审阅在此逐配置保留，用**同一历史文件**同mode的step00作基线；若该文件缺同形状基线则N/A。本附表不参与A组评分。

| stage | dtype | mode | M | N | K | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step00_dequant_bf16 | bfloat16 | 0 | 8 | 576 | 1024 | 12.160 | 12.160 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 0 | 128 | 1024 | 1024 | 14.336 | 14.336 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 0 | 1024 | 1024 | 1024 | 30.624 | 30.624 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 0 | 4096 | 1024 | 1024 | 87.040 | 87.040 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 1 | 8 | 576 | 1024 | 12.224 | 12.224 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 1 | 128 | 1024 | 1024 | 14.336 | 14.336 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 1 | 1024 | 1024 | 1024 | 30.656 | 30.656 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 1 | 4096 | 1024 | 1024 | 88.064 | 88.064 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 12.288 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 2 | 128 | 1024 | 1024 | 15.360 | 15.360 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 2 | 1024 | 1024 | 1024 | 30.720 | 30.720 | 1.000 | 100.0 |
| step00_dequant_bf16 | bfloat16 | 2 | 4096 | 1024 | 1024 | 88.992 | 88.992 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 0 | 8 | 576 | 1024 | 12.288 | 12.288 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 0 | 128 | 1024 | 1024 | 14.336 | 14.336 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 0 | 1024 | 1024 | 1024 | 30.464 | 30.464 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 0 | 4096 | 1024 | 1024 | 87.808 | 87.808 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 1 | 8 | 576 | 1024 | 12.256 | 12.256 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 1 | 128 | 1024 | 1024 | 14.336 | 14.336 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 1 | 1024 | 1024 | 1024 | 30.720 | 30.720 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 1 | 4096 | 1024 | 1024 | 87.744 | 87.744 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 2 | 8 | 576 | 1024 | 12.288 | 12.288 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 2 | 128 | 1024 | 1024 | 15.360 | 15.360 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 2 | 1024 | 1024 | 1024 | 30.720 | 30.720 | 1.000 | 100.0 |
| step00_dequant_bf16 | float16 | 2 | 4096 | 1024 | 1024 | 88.064 | 88.064 | 1.000 | 100.0 |
| step01_fp8_tensor | bfloat16 | 0 | 8 | 576 | 1024 | 12.160 | 8.192 | 1.484 | 148.4 |
| step01_fp8_tensor | bfloat16 | 0 | 128 | 1024 | 1024 | 14.336 | 9.216 | 1.556 | 155.6 |
| step01_fp8_tensor | bfloat16 | 0 | 1024 | 1024 | 1024 | 30.624 | 57.248 | 0.535 | 53.5 |
| step01_fp8_tensor | bfloat16 | 0 | 4096 | 1024 | 1024 | 87.040 | 184.320 | 0.472 | 47.2 |
| step01_fp8_tensor | float16 | 0 | 8 | 576 | 1024 | 12.288 | 8.256 | 1.488 | 148.8 |
| step01_fp8_tensor | float16 | 0 | 128 | 1024 | 1024 | 14.336 | 9.216 | 1.556 | 155.6 |
| step01_fp8_tensor | float16 | 0 | 1024 | 1024 | 1024 | 30.464 | 57.120 | 0.533 | 53.3 |
| step01_fp8_tensor | float16 | 0 | 4096 | 1024 | 1024 | 87.808 | 185.184 | 0.474 | 47.4 |
| step02_token_channel | bfloat16 | 1 | 8 | 576 | 1024 | 12.224 | 8.192 | 1.492 | 149.2 |
| step02_token_channel | bfloat16 | 1 | 128 | 1024 | 1024 | 14.336 | 9.312 | 1.540 | 154.0 |
| step02_token_channel | bfloat16 | 1 | 1024 | 1024 | 1024 | 30.656 | 56.320 | 0.544 | 54.4 |
| step02_token_channel | bfloat16 | 1 | 4096 | 1024 | 1024 | 88.064 | 183.104 | 0.481 | 48.1 |
| step02_token_channel | float16 | 1 | 8 | 576 | 1024 | 12.256 | 8.192 | 1.496 | 149.6 |
| step02_token_channel | float16 | 1 | 128 | 1024 | 1024 | 14.336 | 9.216 | 1.556 | 155.6 |
| step02_token_channel | float16 | 1 | 1024 | 1024 | 1024 | 30.720 | 57.344 | 0.536 | 53.6 |
| step02_token_channel | float16 | 1 | 4096 | 1024 | 1024 | 87.744 | 183.296 | 0.479 | 47.9 |
| step03_block_promotion | bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 10.240 | 1.200 | 120.0 |
| step03_block_promotion | bfloat16 | 2 | 128 | 1024 | 1024 | 15.360 | 13.088 | 1.174 | 117.4 |
| step03_block_promotion | bfloat16 | 2 | 1024 | 1024 | 1024 | 30.720 | 60.192 | 0.510 | 51.0 |
| step03_block_promotion | bfloat16 | 2 | 4096 | 1024 | 1024 | 88.992 | 189.440 | 0.470 | 47.0 |
| step03_block_promotion | float16 | 2 | 8 | 576 | 1024 | 12.288 | 10.240 | 1.200 | 120.0 |
| step03_block_promotion | float16 | 2 | 128 | 1024 | 1024 | 15.360 | 12.576 | 1.221 | 122.1 |
| step03_block_promotion | float16 | 2 | 1024 | 1024 | 1024 | 30.720 | 60.064 | 0.511 | 51.1 |
| step03_block_promotion | float16 | 2 | 4096 | 1024 | 1024 | 88.064 | 189.440 | 0.465 | 46.5 |
| step04_persistent | bfloat16 | 2 | 1 | 128 | 1024 | N/A | 9.504 | N/A | N/A |
| step04_persistent | bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 10.240 | 1.200 | 120.0 |
| step04_persistent | bfloat16 | 2 | 128 | 1024 | 1024 | 15.360 | 13.248 | 1.159 | 115.9 |
| step04_persistent | bfloat16 | 2 | 4096 | 1024 | 1024 | 88.992 | 301.056 | 0.296 | 29.6 |
| step04_persistent | float16 | 2 | 1 | 128 | 1024 | N/A | 10.080 | N/A | N/A |
| step04_persistent | float16 | 2 | 8 | 576 | 1024 | 12.288 | 10.400 | 1.182 | 118.2 |
| step04_persistent | float16 | 2 | 128 | 1024 | 1024 | 15.360 | 13.120 | 1.171 | 117.1 |
| step04_persistent | float16 | 2 | 4096 | 1024 | 1024 | 88.064 | 300.960 | 0.293 | 29.3 |
| step05_l2_swizzle | bfloat16 | 2 | 1 | 128 | 1024 | N/A | 10.176 | N/A | N/A |
| step05_l2_swizzle | bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 11.168 | 1.100 | 110.0 |
| step05_l2_swizzle | bfloat16 | 2 | 128 | 1024 | 1024 | 15.360 | 13.312 | 1.154 | 115.4 |
| step05_l2_swizzle | bfloat16 | 2 | 4096 | 1024 | 1024 | 88.992 | 321.216 | 0.277 | 27.7 |
| step05_l2_swizzle | float16 | 2 | 1 | 128 | 1024 | N/A | 10.240 | N/A | N/A |
| step05_l2_swizzle | float16 | 2 | 8 | 576 | 1024 | 12.288 | 11.136 | 1.103 | 110.3 |
| step05_l2_swizzle | float16 | 2 | 128 | 1024 | 1024 | 15.360 | 13.312 | 1.154 | 115.4 |
| step05_l2_swizzle | float16 | 2 | 4096 | 1024 | 1024 | 88.064 | 320.416 | 0.275 | 27.5 |
| step09_async_pipeline | bfloat16 | 2 | 1 | 128 | 1024 | N/A | 8.192 | N/A | N/A |
| step09_async_pipeline | bfloat16 | 2 | 8 | 576 | 1024 | 12.288 | 8.192 | 1.500 | 150.0 |
| step09_async_pipeline | bfloat16 | 2 | 128 | 1024 | 1024 | 15.360 | 11.264 | 1.364 | 136.4 |
| step09_async_pipeline | bfloat16 | 2 | 4096 | 1024 | 1024 | 88.992 | 268.288 | 0.332 | 33.2 |
| step09_async_pipeline | float16 | 2 | 1 | 128 | 1024 | N/A | 8.192 | N/A | N/A |
| step09_async_pipeline | float16 | 2 | 8 | 576 | 1024 | 12.288 | 8.192 | 1.500 | 150.0 |
| step09_async_pipeline | float16 | 2 | 128 | 1024 | 1024 | 15.360 | 12.064 | 1.273 | 127.3 |
| step09_async_pipeline | float16 | 2 | 4096 | 1024 | 1024 | 88.064 | 268.032 | 0.329 | 32.9 |

## 未实测与解释限制

step10/18需要Hopper，step11/12/13/14需要Blackwell，主路径未实机执行，耗时、加速比、分数全部N/A。证据：[instruction-evidence.json](<../tests/w8a8_block_fp8_matmul/results/instruction-evidence.json>)、[架构未执行日志](<../tests/w8a8_block_fp8_matmul/results/architecture-not-executed.log>)及各阶段分析。SM89的FP4编码正确性不能当原生FP4 GEMM性能。

原始阶段文档部分“vs上一步”列在找不到同mode上一实现时回退step00（见 [document_results.py](<../tests/w8a8_block_fp8_matmul/document_results.py>)），本报告不沿用该标签，所有纯GEMM比率明确对同mode step00。不同精度/scale语义不可为速度静默替换；整体大于或小于100分只说明此固定测试集相对基线的延迟，不代表所有应用或目标架构。
