# FlashAttention：逐阶段 benchmark 与评分

现有数据支持多个独立任务组的实测比较；不能把 21 阶段视为一条同任务累计优化曲线。所有阶段均在下表出现；完整逐配置计时列于后文。

## 计分规则与阅读约定

本报告只使用仓库已有实测结果，不补测、不估算缺失性能。实机为 RTX 4090 / SM89；SM90/SM100 专属主路径仅交叉编译时记为 N/A。GPU kernel / kernel 链在 CUDA Graph 内以 CUDA Event 计时，固定输入反复执行，代表热输入条件，不代表冷显存或整模型吞吐。一般为 5 次预热、10 次有效样本；FA full8192 单独为 3 次预热、5 次样本。

公式：`speedup = baseline median_ms / current median_ms`；`score = 100 * speedup`。基线为 1.000× / 100.0 分。主组对每个配置等权，汇总 `exp(mean(log(speedup)))`，再乘 100 得分；不平均各行已四舍五入的数字。时间转为 μs，保留 3 位；比率 3 位；分数 1 位。胜出数按未舍入比率严格大于 1 判断；相等不计胜出。最差/最好均指逐配置加速比。

每组固定测试交集、配置键和基线；不同组的汇总分不做跨任务排名。N/A 表示缺少等价基线、未执行或配置不支持，不是零分。只统计有计时的成功记录；正确性通过不等于完成性能对比。样本存在波动，微秒级差异尤其应谨慎；本报告不由单轮样本推断统计显著性。原始 `samples_ms` 保留在相对链接的数据文件中，本文保留记录的中位数，不改用最小值或挑选更快历史记录。

计时工具与环境依据：[validation.py](<../tests/FlashAttention/validation.py>)、[validate_full8192.py](<../tests/FlashAttention/validate_full8192.py>)、[项目环境说明](<../README.md>)。

## 全阶段总览

| 阶段 | 实测范围与评分状态 |
| --- | --- |
| step0_materialized | 基础前向固定基线；完整基础矩阵 10 条。 [阶段分析](<step0_materialized/ANALYSIS.md>) |
| step1_shared_allkv | 基础矩阵仅支持 6/10；统一主排名只用所有五阶段共同 6 条，不用各自集合排名。 [阶段分析](<step1_shared_allkv/ANALYSIS.md>) |
| step2_online | 基础前向、边界和 full8192 有实测。 [阶段分析](<step2_online/ANALYSIS.md>) |
| step3_async_double | 基础前向、边界和 full8192 有实测。 [阶段分析](<step3_async_double/ANALYSIS.md>) |
| step4_nonmatmul | 基础前向、边界和 full8192 有实测，负收益照实保留。 [阶段分析](<step4_nonmatmul/ANALYSIS.md>) |
| step4b_tensor_mma | full8192 可比算法延迟；输出输入 dtype，而 step0 输出 FP32。额外 18 条计时缺同形状朴素基线；2 条不支持。 [阶段分析](<step4b_tensor_mma/ANALYSIS.md>) |
| step4c_register_p_mma | 56 配置内部组固定基线；边界 / full8192 可对 step0。 [阶段分析](<step4c_register_p_mma/ANALYSIS.md>) |
| step4d_register_p_async | 56 配置对 step4c，边界 / full8192 对 step0；不可混合两基线。 [阶段分析](<step4d_register_p_async/ANALYSIS.md>) |
| step5a_hopper_tma | 目标架构主路径未执行：延迟 / 加速比 / 分数均 N/A；只保留编译或辅助正确性证据。 [阶段分析](<step5a_hopper_tma/ANALYSIS.md>) |
| step5b_hopper_cooperative | 目标架构主路径未执行：延迟 / 加速比 / 分数均 N/A；只保留编译或辅助正确性证据。 [阶段分析](<step5b_hopper_cooperative/ANALYSIS.md>) |
| step5c_hopper_pingpong | 目标架构主路径未执行：延迟 / 加速比 / 分数均 N/A；只保留编译或辅助正确性证据。 [阶段分析](<step5c_hopper_pingpong/ANALYSIS.md>) |
| step6_hopper_fp8 | SM90 WGMMA 主路径 N/A；4090 的 12 条量化/旋转组件有耗时但无等价参考，不能给整步 Attention 分数。 [阶段分析](<step6_hopper_fp8/ANALYSIS.md>) |
| step7a_blackwell_tmem | 目标架构主路径未执行：延迟 / 加速比 / 分数均 N/A；只保留编译或辅助正确性证据。 [阶段分析](<step7a_blackwell_tmem/ANALYSIS.md>) |
| step7b_partial_exp_lpt | 64 条实测；同 shape/dtype fraction=0,lpt=0 为内部基线。 [阶段分析](<step7b_partial_exp_lpt/ANALYSIS.md>) |
| step7c_twocta_deterministic | 20 条实测，仅 2 条与基础前向严格匹配，余项 N/A。算法 split-K，不是原生两 SM MMA。 [阶段分析](<step7c_twocta_deterministic/ANALYSIS.md>) |
| step7d_native_two_sm | 目标架构主路径未执行：延迟 / 加速比 / 分数均 N/A；只保留编译或辅助正确性证据。 [阶段分析](<step7d_native_two_sm/ANALYSIS.md>) |
| step7e_blackwell_integrated | 目标架构主路径未执行：延迟 / 加速比 / 分数均 N/A；只保留编译或辅助正确性证据。 [阶段分析](<step7e_blackwell_integrated/ANALYSIS.md>) |
| step8a_backward_atomic | 反向固定基线，12 配置；提供 P/O，不含前向重算。 [阶段分析](<step8a_backward_atomic/ANALYSIS.md>) |
| step8b_backward_pairkeys | 12 配置对原子反向基线。 [阶段分析](<step8b_backward_pairkeys/ANALYSIS.md>) |
| step8c_backward_deterministic | 12 配置对原子基线；提供确定性，基线不保证逐位确定。 [阶段分析](<step8c_backward_deterministic/ANALYSIS.md>) |
| step8d_cluster_pairkeys | 目标架构主路径未执行：延迟 / 加速比 / 分数均 N/A；只保留编译或辅助正确性证据。 [阶段分析](<step8d_cluster_pairkeys/ANALYSIS.md>) |

## A. 基础前向：五阶段固定共同集

配置固定 B=1、H=2、Hk=1、D=64、causal=true、非变长、FP32 输出；共同交集为 M/N=(1/128,32/128,128/128) × FP16/BF16，共 **6 配置**。每阶段原始覆盖数依次为 10、6、10、10、10；统一排名均只用 6 配置。基线为 step0。其余 4 配置仍在明细展示但不进入本组汇总。

来源：[step0_materialized-timings.json](<../tests/FlashAttention/results/step0_materialized-timings.json>), [step1_shared_allkv-timings.json](<../tests/FlashAttention/results/step1_shared_allkv-timings.json>), [step2_online-timings.json](<../tests/FlashAttention/results/step2_online-timings.json>), [step3_async_double-timings.json](<../tests/FlashAttention/results/step3_async_double-timings.json>), [step4_nonmatmul-timings.json](<../tests/FlashAttention/results/step4_nonmatmul-timings.json>)；脚本 [validation.py](<../tests/FlashAttention/validation.py>)。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step0_materialized | 6 | 1.000 | 100.0 | 1.000 | 1.000 | 0/6 |
| step1_shared_allkv | 6 | 0.268 | 26.8 | 0.254 | 0.281 | 0/6 |
| step2_online | 6 | 0.225 | 22.5 | 0.202 | 0.262 | 0/6 |
| step3_async_double | 6 | 0.110 | 11.0 | 0.102 | 0.131 | 0/6 |
| step4_nonmatmul | 6 | 0.114 | 11.4 | 0.105 | 0.134 | 0/6 |

### 完整基础逐配置表（46 条）

M/N=256/256、1000/1000 的配置不在五阶段共同集。

| stage | dtype | M | N | D | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step0_materialized | float16 | 1 | 128 | 64 | 17.408 | 17.408 | 1.000 | 100.0 |
| step0_materialized | float16 | 32 | 128 | 64 | 17.408 | 17.408 | 1.000 | 100.0 |
| step0_materialized | float16 | 128 | 128 | 64 | 22.208 | 22.208 | 1.000 | 100.0 |
| step0_materialized | float16 | 256 | 256 | 64 | 42.688 | 42.688 | 1.000 | 100.0 |
| step0_materialized | float16 | 1000 | 1000 | 64 | 330.752 | 330.752 | 1.000 | 100.0 |
| step0_materialized | bfloat16 | 1 | 128 | 64 | 18.432 | 18.432 | 1.000 | 100.0 |
| step0_materialized | bfloat16 | 32 | 128 | 64 | 18.112 | 18.112 | 1.000 | 100.0 |
| step0_materialized | bfloat16 | 128 | 128 | 64 | 22.528 | 22.528 | 1.000 | 100.0 |
| step0_materialized | bfloat16 | 256 | 256 | 64 | 41.984 | 41.984 | 1.000 | 100.0 |
| step0_materialized | bfloat16 | 1000 | 1000 | 64 | 332.800 | 332.800 | 1.000 | 100.0 |
| step1_shared_allkv | float16 | 1 | 128 | 64 | 17.408 | 66.240 | 0.263 | 26.3 |
| step1_shared_allkv | float16 | 32 | 128 | 64 | 17.408 | 68.608 | 0.254 | 25.4 |
| step1_shared_allkv | float16 | 128 | 128 | 64 | 22.208 | 81.888 | 0.271 | 27.1 |
| step1_shared_allkv | bfloat16 | 1 | 128 | 64 | 18.432 | 65.536 | 0.281 | 28.1 |
| step1_shared_allkv | bfloat16 | 32 | 128 | 64 | 18.112 | 68.608 | 0.264 | 26.4 |
| step1_shared_allkv | bfloat16 | 128 | 128 | 64 | 22.528 | 81.920 | 0.275 | 27.5 |
| step2_online | float16 | 1 | 128 | 64 | 17.408 | 84.992 | 0.205 | 20.5 |
| step2_online | float16 | 32 | 128 | 64 | 17.408 | 86.016 | 0.202 | 20.2 |
| step2_online | float16 | 128 | 128 | 64 | 22.208 | 84.992 | 0.261 | 26.1 |
| step2_online | float16 | 256 | 256 | 64 | 42.688 | 166.912 | 0.256 | 25.6 |
| step2_online | float16 | 1000 | 1000 | 64 | 330.752 | 768.000 | 0.431 | 43.1 |
| step2_online | bfloat16 | 1 | 128 | 64 | 18.432 | 84.992 | 0.217 | 21.7 |
| step2_online | bfloat16 | 32 | 128 | 64 | 18.112 | 86.816 | 0.209 | 20.9 |
| step2_online | bfloat16 | 128 | 128 | 64 | 22.528 | 86.016 | 0.262 | 26.2 |
| step2_online | bfloat16 | 256 | 256 | 64 | 41.984 | 168.800 | 0.249 | 24.9 |
| step2_online | bfloat16 | 1000 | 1000 | 64 | 332.800 | 771.072 | 0.432 | 43.2 |
| step3_async_double | float16 | 1 | 128 | 64 | 17.408 | 171.008 | 0.102 | 10.2 |
| step3_async_double | float16 | 32 | 128 | 64 | 17.408 | 169.952 | 0.102 | 10.2 |
| step3_async_double | float16 | 128 | 128 | 64 | 22.208 | 170.048 | 0.131 | 13.1 |
| step3_async_double | float16 | 256 | 256 | 64 | 42.688 | 333.792 | 0.128 | 12.8 |
| step3_async_double | float16 | 1000 | 1000 | 64 | 330.752 | 1285.824 | 0.257 | 25.7 |
| step3_async_double | bfloat16 | 1 | 128 | 64 | 18.432 | 180.896 | 0.102 | 10.2 |
| step3_async_double | bfloat16 | 32 | 128 | 64 | 18.112 | 178.176 | 0.102 | 10.2 |
| step3_async_double | bfloat16 | 128 | 128 | 64 | 22.528 | 178.176 | 0.126 | 12.6 |
| step3_async_double | bfloat16 | 256 | 256 | 64 | 41.984 | 350.208 | 0.120 | 12.0 |
| step3_async_double | bfloat16 | 1000 | 1000 | 64 | 332.800 | 1360.640 | 0.245 | 24.5 |
| step4_nonmatmul | float16 | 1 | 128 | 64 | 17.408 | 165.888 | 0.105 | 10.5 |
| step4_nonmatmul | float16 | 32 | 128 | 64 | 17.408 | 165.888 | 0.105 | 10.5 |
| step4_nonmatmul | float16 | 128 | 128 | 64 | 22.208 | 165.888 | 0.134 | 13.4 |
| step4_nonmatmul | float16 | 256 | 256 | 64 | 42.688 | 324.608 | 0.132 | 13.2 |
| step4_nonmatmul | float16 | 1000 | 1000 | 64 | 330.752 | 1246.208 | 0.265 | 26.5 |
| step4_nonmatmul | bfloat16 | 1 | 128 | 64 | 18.432 | 174.080 | 0.106 | 10.6 |
| step4_nonmatmul | bfloat16 | 32 | 128 | 64 | 18.112 | 171.872 | 0.105 | 10.5 |
| step4_nonmatmul | bfloat16 | 128 | 128 | 64 | 22.528 | 171.968 | 0.131 | 13.1 |
| step4_nonmatmul | bfloat16 | 256 | 256 | 64 | 41.984 | 337.920 | 0.124 | 12.4 |
| step4_nonmatmul | bfloat16 | 1000 | 1000 | 64 | 332.800 | 1309.504 | 0.254 | 25.4 |

## B. full8192 独立组

固定 B=H=Hk=1、M=N=8192、D=128、causal=true、非变长；FP16/BF16 共 **2 配置**，七实现均覆盖。基线 step0。**step4b 输出 FP16/BF16，其余为 FP32**，本组仅表示共同误差预算下的算法延迟比，不是完全相同输出契约的严格性能排名。若要求同输出契约，应排除 4b 或补测；本报告不补测。

来源：[full8192-validation.json](<../tests/FlashAttention/results/full8192-validation.json>)；[validate_full8192.py](<../tests/FlashAttention/validate_full8192.py>)。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step0_materialized | 2 | 1.000 | 100.0 | 1.000 | 1.000 | 0/2 |
| step2_online | 2 | 0.606 | 60.6 | 0.587 | 0.626 | 0/2 |
| step3_async_double | 2 | 1.832 | 183.2 | 1.730 | 1.941 | 2/2 |
| step4_nonmatmul | 2 | 1.860 | 186.0 | 1.778 | 1.946 | 2/2 |
| step4b_tensor_mma | 2 | 33.568 | 3356.8 | 32.663 | 34.498 | 2/2 |
| step4c_register_p_mma | 2 | 2.243 | 224.3 | 2.181 | 2.307 | 2/2 |
| step4d_register_p_async | 2 | 16.893 | 1689.3 | 16.418 | 17.383 | 2/2 |


| stage | dtype | M | N | D | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step0_materialized | float16 | 8192 | 8192 | 128 | 20701.183 | 20701.183 | 1.000 | 100.0 |
| step2_online | float16 | 8192 | 8192 | 128 | 20701.183 | 33068.768 | 0.626 | 62.6 |
| step3_async_double | float16 | 8192 | 8192 | 128 | 20701.183 | 10665.984 | 1.941 | 194.1 |
| step4_nonmatmul | float16 | 8192 | 8192 | 128 | 20701.183 | 10635.168 | 1.946 | 194.6 |
| step4b_tensor_mma | float16 | 8192 | 8192 | 128 | 20701.183 | 600.064 | 34.498 | 3449.8 |
| step4c_register_p_mma | float16 | 8192 | 8192 | 128 | 20701.183 | 8973.952 | 2.307 | 230.7 |
| step4d_register_p_async | float16 | 8192 | 8192 | 128 | 20701.183 | 1190.912 | 17.383 | 1738.3 |
| step0_materialized | bfloat16 | 8192 | 8192 | 128 | 19566.591 | 19566.591 | 1.000 | 100.0 |
| step2_online | bfloat16 | 8192 | 8192 | 128 | 19566.591 | 33358.849 | 0.587 | 58.7 |
| step3_async_double | bfloat16 | 8192 | 8192 | 128 | 19566.591 | 11313.184 | 1.730 | 173.0 |
| step4_nonmatmul | bfloat16 | 8192 | 8192 | 128 | 19566.591 | 11004.768 | 1.778 | 177.8 |
| step4b_tensor_mma | bfloat16 | 8192 | 8192 | 128 | 19566.591 | 599.040 | 32.663 | 3266.3 |
| step4c_register_p_mma | bfloat16 | 8192 | 8192 | 128 | 19566.591 | 8973.312 | 2.181 | 218.1 |
| step4d_register_p_async | bfloat16 | 8192 | 8192 | 128 | 19566.591 | 1191.808 | 16.418 | 1641.8 |

## C. 寄存器 P 内部优化组：56 配置

固定测试交集为两文件完整 56 配置：2 dtype × 7 组 B/H/Hk/M/N/D × causal 0/1 × varlen 0/1。固定基线 step4c，step4d 评价异步双缓冲组合；两者均 FP32 输出。varlen=true 时每批 qlen=max(0,M-i-2)、klen=max(0,N-i-3)，其余满长。不得把本组分数与对朴素实现的分数混排。

来源：[step4c_register_p_mma-validation.json](<../tests/FlashAttention/results/step4c_register_p_mma-validation.json>)、[step4d_register_p_async-validation.json](<../tests/FlashAttention/results/step4d_register_p_async-validation.json>)；[validate_register_p.py](<../tests/FlashAttention/validate_register_p.py>)。历史 [register-p-validation.json](<../tests/FlashAttention/results/register-p-validation.json>) 不重复计入、不择优替换。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step4c_register_p_mma | 56 | 1.000 | 100.0 | 1.000 | 1.000 | 0/56 |
| step4d_register_p_async | 56 | 3.572 | 357.2 | 1.333 | 8.904 | 56/56 |

明细每行同时列基线 step4c 与当前 step4d，完整覆盖双方 112 条计时：

| dtype | B | H | Hk | M | N | D | causal | varlen | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| float16 | 1 | 2 | 1 | 1 | 1 | 64 | False | False | 8.192 | 5.120 | 1.600 | 160.0 |
| float16 | 1 | 2 | 1 | 1 | 1 | 64 | False | True | 8.192 | 5.088 | 1.610 | 161.0 |
| float16 | 1 | 2 | 1 | 1 | 1 | 64 | True | False | 8.352 | 5.888 | 1.418 | 141.8 |
| float16 | 1 | 2 | 1 | 1 | 1 | 64 | True | True | 8.192 | 5.440 | 1.506 | 150.6 |
| float16 | 1 | 4 | 2 | 7 | 17 | 64 | False | False | 17.632 | 7.168 | 2.460 | 246.0 |
| float16 | 1 | 4 | 2 | 7 | 17 | 64 | False | True | 18.272 | 7.168 | 2.549 | 254.9 |
| float16 | 1 | 4 | 2 | 7 | 17 | 64 | True | False | 18.304 | 7.168 | 2.554 | 255.4 |
| float16 | 1 | 4 | 2 | 7 | 17 | 64 | True | True | 18.432 | 7.232 | 2.549 | 254.9 |
| float16 | 2 | 4 | 1 | 17 | 31 | 128 | False | False | 47.104 | 11.168 | 4.218 | 421.8 |
| float16 | 2 | 4 | 1 | 17 | 31 | 128 | False | True | 46.880 | 11.264 | 4.162 | 416.2 |
| float16 | 2 | 4 | 1 | 17 | 31 | 128 | True | False | 46.080 | 10.976 | 4.198 | 419.8 |
| float16 | 2 | 4 | 1 | 17 | 31 | 128 | True | True | 46.912 | 11.936 | 3.930 | 393.0 |
| float16 | 1 | 2 | 2 | 31 | 7 | 128 | False | False | 22.528 | 8.192 | 2.750 | 275.0 |
| float16 | 1 | 2 | 2 | 31 | 7 | 128 | False | True | 22.528 | 9.056 | 2.488 | 248.8 |
| float16 | 1 | 2 | 2 | 31 | 7 | 128 | True | False | 22.528 | 8.160 | 2.761 | 276.1 |
| float16 | 1 | 2 | 2 | 31 | 7 | 128 | True | True | 22.528 | 8.192 | 2.750 | 275.0 |
| float16 | 1 | 2 | 1 | 65 | 67 | 128 | False | False | 97.280 | 18.432 | 5.278 | 527.8 |
| float16 | 1 | 2 | 1 | 65 | 67 | 128 | False | True | 97.280 | 18.560 | 5.241 | 524.1 |
| float16 | 1 | 2 | 1 | 65 | 67 | 128 | True | False | 98.304 | 19.360 | 5.078 | 507.8 |
| float16 | 1 | 2 | 1 | 65 | 67 | 128 | True | True | 98.304 | 19.456 | 5.053 | 505.3 |
| float16 | 1 | 1 | 1 | 1 | 8192 | 128 | False | False | 9701.184 | 1089.536 | 8.904 | 890.4 |
| float16 | 1 | 1 | 1 | 1 | 8192 | 128 | False | True | 8863.744 | 1025.024 | 8.647 | 864.7 |
| float16 | 1 | 1 | 1 | 1 | 8192 | 128 | True | False | 8861.984 | 1126.048 | 7.870 | 787.0 |
| float16 | 1 | 1 | 1 | 1 | 8192 | 128 | True | True | 8862.720 | 1025.184 | 8.645 | 864.5 |
| float16 | 1 | 1 | 1 | 257 | 1000 | 64 | False | False | 571.392 | 115.616 | 4.942 | 494.2 |
| float16 | 1 | 1 | 1 | 257 | 1000 | 64 | False | True | 571.392 | 112.256 | 5.090 | 509.0 |
| float16 | 1 | 1 | 1 | 257 | 1000 | 64 | True | False | 579.584 | 118.944 | 4.873 | 487.3 |
| float16 | 1 | 1 | 1 | 257 | 1000 | 64 | True | True | 580.608 | 121.856 | 4.765 | 476.5 |
| bfloat16 | 1 | 2 | 1 | 1 | 1 | 64 | False | False | 8.192 | 5.184 | 1.580 | 158.0 |
| bfloat16 | 1 | 2 | 1 | 1 | 1 | 64 | False | True | 7.872 | 5.344 | 1.473 | 147.3 |
| bfloat16 | 1 | 2 | 1 | 1 | 1 | 64 | True | False | 8.192 | 6.144 | 1.333 | 133.3 |
| bfloat16 | 1 | 2 | 1 | 1 | 1 | 64 | True | True | 7.552 | 5.408 | 1.396 | 139.6 |
| bfloat16 | 1 | 4 | 2 | 7 | 17 | 64 | False | False | 16.384 | 7.168 | 2.286 | 228.6 |
| bfloat16 | 1 | 4 | 2 | 7 | 17 | 64 | False | True | 16.384 | 7.168 | 2.286 | 228.6 |
| bfloat16 | 1 | 4 | 2 | 7 | 17 | 64 | True | False | 16.384 | 7.168 | 2.286 | 228.6 |
| bfloat16 | 1 | 4 | 2 | 7 | 17 | 64 | True | True | 16.384 | 7.168 | 2.286 | 228.6 |
| bfloat16 | 2 | 4 | 1 | 17 | 31 | 128 | False | False | 41.984 | 10.592 | 3.964 | 396.4 |
| bfloat16 | 2 | 4 | 1 | 17 | 31 | 128 | False | True | 42.688 | 11.264 | 3.790 | 379.0 |
| bfloat16 | 2 | 4 | 1 | 17 | 31 | 128 | True | False | 41.984 | 11.232 | 3.738 | 373.8 |
| bfloat16 | 2 | 4 | 1 | 17 | 31 | 128 | True | True | 41.984 | 11.264 | 3.727 | 372.7 |
| bfloat16 | 1 | 2 | 2 | 31 | 7 | 128 | False | False | 20.352 | 9.024 | 2.255 | 225.5 |
| bfloat16 | 1 | 2 | 2 | 31 | 7 | 128 | False | True | 20.192 | 8.256 | 2.446 | 244.6 |
| bfloat16 | 1 | 2 | 2 | 31 | 7 | 128 | True | False | 20.320 | 8.032 | 2.530 | 253.0 |
| bfloat16 | 1 | 2 | 2 | 31 | 7 | 128 | True | True | 20.128 | 8.192 | 2.457 | 245.7 |
| bfloat16 | 1 | 2 | 1 | 65 | 67 | 128 | False | False | 88.992 | 18.432 | 4.828 | 482.8 |
| bfloat16 | 1 | 2 | 1 | 65 | 67 | 128 | False | True | 89.024 | 18.432 | 4.830 | 483.0 |
| bfloat16 | 1 | 2 | 1 | 65 | 67 | 128 | True | False | 89.920 | 19.392 | 4.637 | 463.7 |
| bfloat16 | 1 | 2 | 1 | 65 | 67 | 128 | True | True | 89.280 | 19.456 | 4.589 | 458.9 |
| bfloat16 | 1 | 1 | 1 | 1 | 8192 | 128 | False | False | 8861.632 | 1089.536 | 8.133 | 813.3 |
| bfloat16 | 1 | 1 | 1 | 1 | 8192 | 128 | False | True | 8862.720 | 1025.024 | 8.646 | 864.6 |
| bfloat16 | 1 | 1 | 1 | 1 | 8192 | 128 | True | False | 8862.720 | 1126.400 | 7.868 | 786.8 |
| bfloat16 | 1 | 1 | 1 | 1 | 8192 | 128 | True | True | 8862.720 | 1025.024 | 8.646 | 864.6 |
| bfloat16 | 1 | 1 | 1 | 257 | 1000 | 64 | False | False | 572.416 | 109.568 | 5.224 | 522.4 |
| bfloat16 | 1 | 1 | 1 | 257 | 1000 | 64 | False | True | 572.416 | 111.744 | 5.123 | 512.3 |
| bfloat16 | 1 | 1 | 1 | 257 | 1000 | 64 | True | False | 580.608 | 118.880 | 4.884 | 488.4 |
| bfloat16 | 1 | 1 | 1 | 257 | 1000 | 64 | True | True | 579.584 | 121.856 | 4.756 | 475.6 |

## D. 软件 exp / LPT 内部组

固定 B=1,H=2,Hk=1,causal=true,非变长。每个 fraction/lpt 策略在同一 **8 配置**（2 dtype × 4 M/N/D）上汇总；每配置固定基线 fraction=0,lpt=0。fraction=10/25/100 表示软件指数比例，lpt 表示调度选项；不是相对于 step0 的分数。软件 exp 改变数值近似，误差以原始记录为准。

来源：[partial-exp-validation.json](<../tests/FlashAttention/results/partial-exp-validation.json>)；[validate_partial_exp.py](<../tests/FlashAttention/validate_partial_exp.py>)。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| fraction=0,lpt=0 | 8 | 1.000 | 100.0 | 1.000 | 1.000 | 0/8 |
| fraction=0,lpt=1 | 8 | 1.000 | 100.0 | 0.999 | 1.001 | 5/8 |
| fraction=10,lpt=0 | 8 | 1.011 | 101.1 | 0.999 | 1.094 | 5/8 |
| fraction=10,lpt=1 | 8 | 1.011 | 101.1 | 0.998 | 1.094 | 6/8 |
| fraction=25,lpt=0 | 8 | 1.011 | 101.1 | 0.999 | 1.094 | 5/8 |
| fraction=25,lpt=1 | 8 | 1.011 | 101.1 | 0.999 | 1.094 | 4/8 |
| fraction=100,lpt=0 | 8 | 1.011 | 101.1 | 0.998 | 1.094 | 6/8 |
| fraction=100,lpt=1 | 8 | 1.011 | 101.1 | 0.999 | 1.094 | 5/8 |


| dtype | M | N | D | fraction | lpt | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| float16 | 7 | 31 | 64 | 0 | 0 | 579.584 | 579.584 | 1.000 | 100.0 |
| float16 | 7 | 31 | 64 | 0 | 1 | 579.584 | 580.384 | 0.999 | 99.9 |
| float16 | 7 | 31 | 64 | 10 | 0 | 579.584 | 579.904 | 0.999 | 99.9 |
| float16 | 7 | 31 | 64 | 10 | 1 | 579.584 | 580.480 | 0.998 | 99.8 |
| float16 | 7 | 31 | 64 | 25 | 0 | 579.584 | 580.256 | 0.999 | 99.9 |
| float16 | 7 | 31 | 64 | 25 | 1 | 579.584 | 579.936 | 0.999 | 99.9 |
| float16 | 7 | 31 | 64 | 100 | 0 | 579.584 | 580.512 | 0.998 | 99.8 |
| float16 | 7 | 31 | 64 | 100 | 1 | 579.584 | 580.416 | 0.999 | 99.9 |
| float16 | 128 | 128 | 128 | 0 | 0 | 2725.536 | 2725.536 | 1.000 | 100.0 |
| float16 | 128 | 128 | 128 | 0 | 1 | 2725.536 | 2724.864 | 1.000 | 100.0 |
| float16 | 128 | 128 | 128 | 10 | 0 | 2725.536 | 2492.416 | 1.094 | 109.4 |
| float16 | 128 | 128 | 128 | 10 | 1 | 2725.536 | 2490.400 | 1.094 | 109.4 |
| float16 | 128 | 128 | 128 | 25 | 0 | 2725.536 | 2491.200 | 1.094 | 109.4 |
| float16 | 128 | 128 | 128 | 25 | 1 | 2725.536 | 2490.432 | 1.094 | 109.4 |
| float16 | 128 | 128 | 128 | 100 | 0 | 2725.536 | 2490.400 | 1.094 | 109.4 |
| float16 | 128 | 128 | 128 | 100 | 1 | 2725.536 | 2490.368 | 1.094 | 109.4 |
| float16 | 1 | 1000 | 64 | 0 | 0 | 17149.792 | 17149.792 | 1.000 | 100.0 |
| float16 | 1 | 1000 | 64 | 0 | 1 | 17149.792 | 17147.903 | 1.000 | 100.0 |
| float16 | 1 | 1000 | 64 | 10 | 0 | 17149.792 | 17150.112 | 1.000 | 100.0 |
| float16 | 1 | 1000 | 64 | 10 | 1 | 17149.792 | 17147.903 | 1.000 | 100.0 |
| float16 | 1 | 1000 | 64 | 25 | 0 | 17149.792 | 17147.903 | 1.000 | 100.0 |
| float16 | 1 | 1000 | 64 | 25 | 1 | 17149.792 | 17152.000 | 1.000 | 100.0 |
| float16 | 1 | 1000 | 64 | 100 | 0 | 17149.792 | 17147.903 | 1.000 | 100.0 |
| float16 | 1 | 1000 | 64 | 100 | 1 | 17149.792 | 17152.096 | 1.000 | 100.0 |
| float16 | 256 | 256 | 64 | 0 | 0 | 4432.064 | 4432.064 | 1.000 | 100.0 |
| float16 | 256 | 256 | 64 | 0 | 1 | 4432.064 | 4428.640 | 1.001 | 100.1 |
| float16 | 256 | 256 | 64 | 10 | 0 | 4432.064 | 4431.840 | 1.000 | 100.0 |
| float16 | 256 | 256 | 64 | 10 | 1 | 4432.064 | 4429.632 | 1.001 | 100.1 |
| float16 | 256 | 256 | 64 | 25 | 0 | 4432.064 | 4430.848 | 1.000 | 100.0 |
| float16 | 256 | 256 | 64 | 25 | 1 | 4432.064 | 4428.608 | 1.001 | 100.1 |
| float16 | 256 | 256 | 64 | 100 | 0 | 4432.064 | 4429.696 | 1.001 | 100.1 |
| float16 | 256 | 256 | 64 | 100 | 1 | 4432.064 | 4428.448 | 1.001 | 100.1 |
| bfloat16 | 7 | 31 | 64 | 0 | 0 | 528.352 | 528.352 | 1.000 | 100.0 |
| bfloat16 | 7 | 31 | 64 | 0 | 1 | 528.352 | 528.384 | 1.000 | 100.0 |
| bfloat16 | 7 | 31 | 64 | 10 | 0 | 528.352 | 528.384 | 1.000 | 100.0 |
| bfloat16 | 7 | 31 | 64 | 10 | 1 | 528.352 | 528.320 | 1.000 | 100.0 |
| bfloat16 | 7 | 31 | 64 | 25 | 0 | 528.352 | 528.384 | 1.000 | 100.0 |
| bfloat16 | 7 | 31 | 64 | 25 | 1 | 528.352 | 528.384 | 1.000 | 100.0 |
| bfloat16 | 7 | 31 | 64 | 100 | 0 | 528.352 | 528.320 | 1.000 | 100.0 |
| bfloat16 | 7 | 31 | 64 | 100 | 1 | 528.352 | 528.384 | 1.000 | 100.0 |
| bfloat16 | 128 | 128 | 128 | 0 | 0 | 2493.280 | 2493.280 | 1.000 | 100.0 |
| bfloat16 | 128 | 128 | 128 | 0 | 1 | 2493.280 | 2492.416 | 1.000 | 100.0 |
| bfloat16 | 128 | 128 | 128 | 10 | 0 | 2493.280 | 2492.416 | 1.000 | 100.0 |
| bfloat16 | 128 | 128 | 128 | 10 | 1 | 2493.280 | 2492.416 | 1.000 | 100.0 |
| bfloat16 | 128 | 128 | 128 | 25 | 0 | 2493.280 | 2492.640 | 1.000 | 100.0 |
| bfloat16 | 128 | 128 | 128 | 25 | 1 | 2493.280 | 2492.416 | 1.000 | 100.0 |
| bfloat16 | 128 | 128 | 128 | 100 | 0 | 2493.280 | 2492.352 | 1.000 | 100.0 |
| bfloat16 | 128 | 128 | 128 | 100 | 1 | 2493.280 | 2491.392 | 1.001 | 100.1 |
| bfloat16 | 1 | 1000 | 64 | 0 | 0 | 17013.760 | 17013.760 | 1.000 | 100.0 |
| bfloat16 | 1 | 1000 | 64 | 0 | 1 | 17013.760 | 17014.721 | 1.000 | 100.0 |
| bfloat16 | 1 | 1000 | 64 | 10 | 0 | 17013.760 | 17012.417 | 1.000 | 100.0 |
| bfloat16 | 1 | 1000 | 64 | 10 | 1 | 17013.760 | 17013.760 | 1.000 | 100.0 |
| bfloat16 | 1 | 1000 | 64 | 25 | 0 | 17013.760 | 17014.784 | 1.000 | 100.0 |
| bfloat16 | 1 | 1000 | 64 | 25 | 1 | 17013.760 | 17013.760 | 1.000 | 100.0 |
| bfloat16 | 1 | 1000 | 64 | 100 | 0 | 17013.760 | 17013.760 | 1.000 | 100.0 |
| bfloat16 | 1 | 1000 | 64 | 100 | 1 | 17013.760 | 17012.960 | 1.000 | 100.0 |
| bfloat16 | 256 | 256 | 64 | 0 | 0 | 4405.568 | 4405.568 | 1.000 | 100.0 |
| bfloat16 | 256 | 256 | 64 | 0 | 1 | 4405.568 | 4404.128 | 1.000 | 100.0 |
| bfloat16 | 256 | 256 | 64 | 10 | 0 | 4405.568 | 4405.248 | 1.000 | 100.0 |
| bfloat16 | 256 | 256 | 64 | 10 | 1 | 4405.568 | 4404.096 | 1.000 | 100.0 |
| bfloat16 | 256 | 256 | 64 | 25 | 0 | 4405.568 | 4405.248 | 1.000 | 100.0 |
| bfloat16 | 256 | 256 | 64 | 25 | 1 | 4405.568 | 4403.200 | 1.001 | 100.1 |
| bfloat16 | 256 | 256 | 64 | 100 | 0 | 4405.568 | 4404.224 | 1.000 | 100.0 |
| bfloat16 | 256 | 256 | 64 | 100 | 1 | 4405.568 | 4403.200 | 1.001 | 100.1 |

## E. 双 CTA split-K

固定 B=1,H=2,Hk=1,非变长，FP32 输出。20 条记录中只有 M1/N128/D64、causal=1 × 两 dtype 与基础计时严格匹配，故 **覆盖 2/20**；其余 18 条只报耗时 N/A。N8192 的边界组虽同 M/N，但 H 或 D 不同，不强行匹配。基线为基础文件 step0；不同运行记录的输入与样本不配对，结果是历史中位数之比。

来源：[splitk-validation.json](<../tests/FlashAttention/results/splitk-validation.json>)；[benchmark_splitk.py](<../tests/FlashAttention/benchmark_splitk.py>)。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step7c（仅严格交集） | 2 | 0.313 | 31.3 | 0.304 | 0.323 | 0/2 |


| dtype | M | N | D | causal | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| float16 | 1 | 128 | 64 | 0 | N/A | 55.296 | N/A | N/A |
| float16 | 1 | 128 | 64 | 1 | 17.408 | 57.248 | 0.304 | 30.4 |
| float16 | 7 | 31 | 64 | 0 | N/A | 17.280 | N/A | N/A |
| float16 | 7 | 31 | 64 | 1 | N/A | 17.408 | N/A | N/A |
| float16 | 31 | 7 | 128 | 0 | N/A | 8.000 | N/A | N/A |
| float16 | 31 | 7 | 128 | 1 | N/A | 8.032 | N/A | N/A |
| float16 | 128 | 128 | 128 | 0 | N/A | 62.464 | N/A | N/A |
| float16 | 128 | 128 | 128 | 1 | N/A | 63.488 | N/A | N/A |
| float16 | 1 | 8192 | 128 | 0 | N/A | 3298.304 | N/A | N/A |
| float16 | 1 | 8192 | 128 | 1 | N/A | 3368.672 | N/A | N/A |
| bfloat16 | 1 | 128 | 64 | 0 | N/A | 56.224 | N/A | N/A |
| bfloat16 | 1 | 128 | 64 | 1 | 18.432 | 57.056 | 0.323 | 32.3 |
| bfloat16 | 7 | 31 | 64 | 0 | N/A | 15.360 | N/A | N/A |
| bfloat16 | 7 | 31 | 64 | 1 | N/A | 15.360 | N/A | N/A |
| bfloat16 | 31 | 7 | 128 | 0 | N/A | 7.168 | N/A | N/A |
| bfloat16 | 31 | 7 | 128 | 1 | N/A | 7.168 | N/A | N/A |
| bfloat16 | 128 | 128 | 128 | 0 | N/A | 57.056 | N/A | N/A |
| bfloat16 | 128 | 128 | 128 | 1 | N/A | 58.368 | N/A | N/A |
| bfloat16 | 1 | 8192 | 128 | 0 | N/A | 3013.632 | N/A | N/A |
| bfloat16 | 1 | 8192 | 128 | 1 | N/A | 3077.120 | N/A | N/A |

## F. 反向原子基线组

固定交集 **12 配置**（2 dtype × 3 B/H/Hk/M/N/D × causal0/1）；三实现全部覆盖。基线 step8a。计时输入已有 FP32 P/O，不含前向或重算；输出 dQ/dK/dV 为 FP32。step8c 增加确定性保证，原子基线不保证重复逐位一致，因此比率需连同保证一起解读。

来源：[backward-validation.json](<../tests/FlashAttention/results/backward-validation.json>)；[validate_backward.py](<../tests/FlashAttention/validate_backward.py>)。

| 实现 / 配置 | 覆盖数 | 几何平均加速比 | 分数 | 最差加速比 | 最好加速比 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step8a_backward_atomic | 12 | 1.000 | 100.0 | 1.000 | 1.000 | 0/12 |
| step8b_backward_pairkeys | 12 | 1.015 | 101.5 | 0.905 | 1.066 | 6/12 |
| step8c_backward_deterministic | 12 | 0.824 | 82.4 | 0.667 | 0.944 | 0/12 |


| stage | dtype | B | H | Hk | M | N | D | causal | repeated_bitexact | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step8a_backward_atomic | float16 | 1 | 2 | 1 | 7 | 17 | 32 | 0 | False | 10.240 | 10.240 | 1.000 | 100.0 |
| step8a_backward_atomic | float16 | 1 | 2 | 1 | 7 | 17 | 32 | 1 | False | 10.112 | 10.112 | 1.000 | 100.0 |
| step8a_backward_atomic | float16 | 2 | 4 | 2 | 17 | 31 | 64 | 0 | False | 17.408 | 17.408 | 1.000 | 100.0 |
| step8a_backward_atomic | float16 | 2 | 4 | 2 | 17 | 31 | 64 | 1 | False | 17.408 | 17.408 | 1.000 | 100.0 |
| step8a_backward_atomic | float16 | 1 | 2 | 2 | 31 | 7 | 128 | 0 | False | 9.184 | 9.184 | 1.000 | 100.0 |
| step8a_backward_atomic | float16 | 1 | 2 | 2 | 31 | 7 | 128 | 1 | False | 9.216 | 9.216 | 1.000 | 100.0 |
| step8a_backward_atomic | bfloat16 | 1 | 2 | 1 | 7 | 17 | 32 | 0 | False | 10.912 | 10.912 | 1.000 | 100.0 |
| step8a_backward_atomic | bfloat16 | 1 | 2 | 1 | 7 | 17 | 32 | 1 | False | 9.888 | 9.888 | 1.000 | 100.0 |
| step8a_backward_atomic | bfloat16 | 2 | 4 | 2 | 17 | 31 | 64 | 0 | False | 17.408 | 17.408 | 1.000 | 100.0 |
| step8a_backward_atomic | bfloat16 | 2 | 4 | 2 | 17 | 31 | 64 | 1 | False | 17.408 | 17.408 | 1.000 | 100.0 |
| step8a_backward_atomic | bfloat16 | 1 | 2 | 2 | 31 | 7 | 128 | 0 | False | 8.192 | 8.192 | 1.000 | 100.0 |
| step8a_backward_atomic | bfloat16 | 1 | 2 | 2 | 31 | 7 | 128 | 1 | False | 9.216 | 9.216 | 1.000 | 100.0 |
| step8b_backward_pairkeys | float16 | 1 | 2 | 1 | 7 | 17 | 32 | 0 | False | 10.240 | 10.240 | 1.000 | 100.0 |
| step8b_backward_pairkeys | float16 | 1 | 2 | 1 | 7 | 17 | 32 | 1 | False | 10.112 | 10.240 | 0.987 | 98.7 |
| step8b_backward_pairkeys | float16 | 2 | 4 | 2 | 17 | 31 | 64 | 0 | False | 17.408 | 16.384 | 1.063 | 106.3 |
| step8b_backward_pairkeys | float16 | 2 | 4 | 2 | 17 | 31 | 64 | 1 | False | 17.408 | 16.384 | 1.063 | 106.3 |
| step8b_backward_pairkeys | float16 | 1 | 2 | 2 | 31 | 7 | 128 | 0 | False | 9.184 | 9.216 | 0.997 | 99.7 |
| step8b_backward_pairkeys | float16 | 1 | 2 | 2 | 31 | 7 | 128 | 1 | False | 9.216 | 8.960 | 1.029 | 102.9 |
| step8b_backward_pairkeys | bfloat16 | 1 | 2 | 1 | 7 | 17 | 32 | 0 | False | 10.912 | 10.240 | 1.066 | 106.6 |
| step8b_backward_pairkeys | bfloat16 | 1 | 2 | 1 | 7 | 17 | 32 | 1 | False | 9.888 | 10.240 | 0.966 | 96.6 |
| step8b_backward_pairkeys | bfloat16 | 2 | 4 | 2 | 17 | 31 | 64 | 0 | False | 17.408 | 16.384 | 1.063 | 106.3 |
| step8b_backward_pairkeys | bfloat16 | 2 | 4 | 2 | 17 | 31 | 64 | 1 | False | 17.408 | 16.384 | 1.063 | 106.3 |
| step8b_backward_pairkeys | bfloat16 | 1 | 2 | 2 | 31 | 7 | 128 | 0 | False | 8.192 | 9.056 | 0.905 | 90.5 |
| step8b_backward_pairkeys | bfloat16 | 1 | 2 | 2 | 31 | 7 | 128 | 1 | False | 9.216 | 9.216 | 1.000 | 100.0 |
| step8c_backward_deterministic | float16 | 1 | 2 | 1 | 7 | 17 | 32 | 0 | True | 10.240 | 15.360 | 0.667 | 66.7 |
| step8c_backward_deterministic | float16 | 1 | 2 | 1 | 7 | 17 | 32 | 1 | True | 10.112 | 13.152 | 0.769 | 76.9 |
| step8c_backward_deterministic | float16 | 2 | 4 | 2 | 17 | 31 | 64 | 0 | True | 17.408 | 18.432 | 0.944 | 94.4 |
| step8c_backward_deterministic | float16 | 2 | 4 | 2 | 17 | 31 | 64 | 1 | True | 17.408 | 18.432 | 0.944 | 94.4 |
| step8c_backward_deterministic | float16 | 1 | 2 | 2 | 31 | 7 | 128 | 0 | True | 9.184 | 11.264 | 0.815 | 81.5 |
| step8c_backward_deterministic | float16 | 1 | 2 | 2 | 31 | 7 | 128 | 1 | True | 9.216 | 11.264 | 0.818 | 81.8 |
| step8c_backward_deterministic | bfloat16 | 1 | 2 | 1 | 7 | 17 | 32 | 0 | True | 10.912 | 13.312 | 0.820 | 82.0 |
| step8c_backward_deterministic | bfloat16 | 1 | 2 | 1 | 7 | 17 | 32 | 1 | True | 9.888 | 13.312 | 0.743 | 74.3 |
| step8c_backward_deterministic | bfloat16 | 2 | 4 | 2 | 17 | 31 | 64 | 0 | True | 17.408 | 18.432 | 0.944 | 94.4 |
| step8c_backward_deterministic | bfloat16 | 2 | 4 | 2 | 17 | 31 | 64 | 1 | True | 17.408 | 18.432 | 0.944 | 94.4 |
| step8c_backward_deterministic | bfloat16 | 1 | 2 | 2 | 31 | 7 | 128 | 0 | True | 8.192 | 11.264 | 0.727 | 72.7 |
| step8c_backward_deterministic | bfloat16 | 1 | 2 | 2 | 31 | 7 | 128 | 1 | True | 9.216 | 11.264 | 0.818 | 81.8 |

## G. 边界附表：40 条计时

来源：[edge-validation.json](<../tests/FlashAttention/results/edge-validation.json>)；[validate_edges.py](<../tests/FlashAttention/validate_edges.py>)。固定 B1/H2/Hk1/D64/causal1/非变长/FP32 输出。以同文件 step0 为基线，仅逐项对照，不与主组混合汇总。空 M/N 的正确性记录无计时，容量拒绝也不是零耗时。

| stage | dtype | M | N | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| step0_materialized | float16 | 1 | 8192 | 458.752 | 458.752 | 1.000 | 100.0 |
| step0_materialized | float16 | 129 | 257 | 36.864 | 36.864 | 1.000 | 100.0 |
| step0_materialized | float16 | 1 | 1 | 7.168 | 7.168 | 1.000 | 100.0 |
| step0_materialized | bfloat16 | 1 | 8192 | 465.920 | 465.920 | 1.000 | 100.0 |
| step0_materialized | bfloat16 | 129 | 257 | 36.864 | 36.864 | 1.000 | 100.0 |
| step0_materialized | bfloat16 | 1 | 1 | 7.168 | 7.168 | 1.000 | 100.0 |
| step1_shared_allkv | float16 | 129 | 257 | 36.864 | 389.120 | 0.095 | 9.5 |
| step1_shared_allkv | float16 | 1 | 1 | 7.168 | 4.928 | 1.455 | 145.5 |
| step1_shared_allkv | bfloat16 | 129 | 257 | 36.864 | 388.096 | 0.095 | 9.5 |
| step1_shared_allkv | bfloat16 | 1 | 1 | 7.168 | 4.192 | 1.710 | 171.0 |
| step2_online | float16 | 1 | 8192 | 458.752 | 5257.408 | 0.087 | 8.7 |
| step2_online | float16 | 129 | 257 | 36.864 | 169.984 | 0.217 | 21.7 |
| step2_online | float16 | 1 | 1 | 7.168 | 6.144 | 1.167 | 116.7 |
| step2_online | bfloat16 | 1 | 8192 | 465.920 | 4749.344 | 0.098 | 9.8 |
| step2_online | bfloat16 | 129 | 257 | 36.864 | 155.520 | 0.237 | 23.7 |
| step2_online | bfloat16 | 1 | 1 | 7.168 | 5.408 | 1.325 | 132.5 |
| step3_async_double | float16 | 1 | 8192 | 458.752 | 9520.128 | 0.048 | 4.8 |
| step3_async_double | float16 | 129 | 257 | 36.864 | 304.768 | 0.121 | 12.1 |
| step3_async_double | float16 | 1 | 1 | 7.168 | 6.944 | 1.032 | 103.2 |
| step3_async_double | bfloat16 | 1 | 8192 | 465.920 | 10078.208 | 0.046 | 4.6 |
| step3_async_double | bfloat16 | 129 | 257 | 36.864 | 321.536 | 0.115 | 11.5 |
| step3_async_double | bfloat16 | 1 | 1 | 7.168 | 7.104 | 1.009 | 100.9 |
| step4_nonmatmul | float16 | 1 | 8192 | 458.752 | 9240.576 | 0.050 | 5.0 |
| step4_nonmatmul | float16 | 129 | 257 | 36.864 | 295.680 | 0.125 | 12.5 |
| step4_nonmatmul | float16 | 1 | 1 | 7.168 | 10.592 | 0.677 | 67.7 |
| step4_nonmatmul | bfloat16 | 1 | 8192 | 465.920 | 9694.208 | 0.048 | 4.8 |
| step4_nonmatmul | bfloat16 | 129 | 257 | 36.864 | 309.248 | 0.119 | 11.9 |
| step4_nonmatmul | bfloat16 | 1 | 1 | 7.168 | 7.104 | 1.009 | 100.9 |
| step4c_register_p_mma | float16 | 1 | 8192 | 458.752 | 4368.384 | 0.105 | 10.5 |
| step4c_register_p_mma | float16 | 129 | 257 | 36.864 | 153.376 | 0.240 | 24.0 |
| step4c_register_p_mma | float16 | 1 | 1 | 7.168 | 7.488 | 0.957 | 95.7 |
| step4c_register_p_mma | bfloat16 | 1 | 8192 | 465.920 | 4368.704 | 0.107 | 10.7 |
| step4c_register_p_mma | bfloat16 | 129 | 257 | 36.864 | 152.800 | 0.241 | 24.1 |
| step4c_register_p_mma | bfloat16 | 1 | 1 | 7.168 | 8.192 | 0.875 | 87.5 |
| step4d_register_p_async | float16 | 1 | 8192 | 458.752 | 721.920 | 0.635 | 63.5 |
| step4d_register_p_async | float16 | 129 | 257 | 36.864 | 31.744 | 1.161 | 116.1 |
| step4d_register_p_async | float16 | 1 | 1 | 7.168 | 5.024 | 1.427 | 142.7 |
| step4d_register_p_async | bfloat16 | 1 | 8192 | 465.920 | 716.800 | 0.650 | 65.0 |
| step4d_register_p_async | bfloat16 | 129 | 257 | 36.864 | 31.744 | 1.161 | 116.1 |
| step4d_register_p_async | bfloat16 | 1 | 1 | 7.168 | 5.120 | 1.400 | 140.0 |

## H. Tensor Core 附加配置及 FP8 组件

[tensor-validation.json](<../tests/FlashAttention/results/tensor-validation.json>) 有 18 条有效计时、2 条 UNSUPPORTED。此集合缺对应朴素计时，因此均不打分；输出为输入 dtype。脚本：[validate_tensor.py](<../tests/FlashAttention/validate_tensor.py>)。

| dtype | B | H | Hk | M | N | D | causal | status | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| float16 | 1 | 1 | 1 | 1 | 1 | 64 | 0 | PASS | N/A | 6.048 | N/A | N/A |
| float16 | 1 | 1 | 1 | 1 | 1 | 64 | 1 | PASS | N/A | 6.144 | N/A | N/A |
| float16 | 1 | 4 | 2 | 17 | 31 | 64 | 0 | PASS | N/A | 17.408 | N/A | N/A |
| float16 | 1 | 4 | 2 | 17 | 31 | 64 | 1 | PASS | N/A | 18.336 | N/A | N/A |
| float16 | 2 | 4 | 1 | 127 | 129 | 128 | 0 | PASS | N/A | 128.672 | N/A | N/A |
| float16 | 2 | 4 | 1 | 127 | 129 | 128 | 1 | PASS | N/A | 128.000 | N/A | N/A |
| float16 | 1 | 2 | 2 | 31 | 17 | 256 | 0 | PASS | N/A | 20.416 | N/A | N/A |
| float16 | — | — | — | 31 | 17 | 256 | 1 | UNSUPPORTED_NEGATIVE_DIAGONAL | N/A | N/A | N/A | N/A |
| float16 | 1 | 1 | 1 | 1000 | 1000 | 64 | 0 | PASS | N/A | 56.320 | N/A | N/A |
| float16 | 1 | 1 | 1 | 1000 | 1000 | 64 | 1 | PASS | N/A | 53.248 | N/A | N/A |
| bfloat16 | 1 | 1 | 1 | 1 | 1 | 64 | 0 | PASS | N/A | 6.112 | N/A | N/A |
| bfloat16 | 1 | 1 | 1 | 1 | 1 | 64 | 1 | PASS | N/A | 6.144 | N/A | N/A |
| bfloat16 | 1 | 4 | 2 | 17 | 31 | 64 | 0 | PASS | N/A | 17.408 | N/A | N/A |
| bfloat16 | 1 | 4 | 2 | 17 | 31 | 64 | 1 | PASS | N/A | 17.408 | N/A | N/A |
| bfloat16 | 2 | 4 | 1 | 127 | 129 | 128 | 0 | PASS | N/A | 128.000 | N/A | N/A |
| bfloat16 | 2 | 4 | 1 | 127 | 129 | 128 | 1 | PASS | N/A | 127.712 | N/A | N/A |
| bfloat16 | 1 | 2 | 2 | 31 | 17 | 256 | 0 | PASS | N/A | 19.456 | N/A | N/A |
| bfloat16 | — | — | — | 31 | 17 | 256 | 1 | UNSUPPORTED_NEGATIVE_DIAGONAL | N/A | N/A | N/A | N/A |
| bfloat16 | 1 | 1 | 1 | 1000 | 1000 | 64 | 0 | PASS | N/A | 56.320 | N/A | N/A |
| bfloat16 | 1 | 1 | 1 | 1000 | 1000 | 64 | 1 | PASS | N/A | 54.272 | N/A | N/A |

FP8 组件 [fp8-transform-timings.json](<../tests/FlashAttention/results/fp8-transform-timings.json>) 的 12 条只测量化 / 可选旋转；rotation0/1 任务不同，不相除。脚本 [benchmark_fp8_transform.py](<../tests/FlashAttention/benchmark_fp8_transform.py>)。

| dtype | D | rows | rotation | 基线 μs | 当前 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float16 | 128 | 1 | 0 | N/A | 4.096 | N/A | N/A |
| float16 | 128 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| float16 | 128 | 128 | 0 | N/A | 5.376 | N/A | N/A |
| float16 | 128 | 128 | 1 | N/A | 6.048 | N/A | N/A |
| float16 | 128 | 8192 | 0 | N/A | 17.120 | N/A | N/A |
| float16 | 128 | 8192 | 1 | N/A | 27.616 | N/A | N/A |
| bfloat16 | 128 | 1 | 0 | N/A | 5.312 | N/A | N/A |
| bfloat16 | 128 | 1 | 1 | N/A | 4.096 | N/A | N/A |
| bfloat16 | 128 | 128 | 0 | N/A | 4.096 | N/A | N/A |
| bfloat16 | 128 | 128 | 1 | N/A | 5.824 | N/A | N/A |
| bfloat16 | 128 | 8192 | 0 | N/A | 17.216 | N/A | N/A |
| bfloat16 | 128 | 8192 | 1 | N/A | 27.456 | N/A | N/A |

## 未实测与证据边界

架构证据见 [architecture-instruction-evidence.json](<../tests/FlashAttention/results/architecture-instruction-evidence.json>)、[架构未运行日志](<../tests/FlashAttention/results/architecture-not-executed.log>)。step5a/5b/5c/6 的 SM90 主路径和 step7a/7d/7e/8d 的 SM100 主路径没有目标实机耗时；必须记 N/A。[fp8-recipe-validation.json](<../tests/FlashAttention/results/fp8-recipe-validation.json>) 的配方、[two-sm-embedding-validation.json](<../tests/FlashAttention/results/two-sm-embedding-validation.json>) 的嵌入等价性、[lpt-scheduler-validation.json](<../tests/FlashAttention/results/lpt-scheduler-validation.json>) 的调度双射均不替代主路径 benchmark。

本报告采用每个任务组指定来源；无基线项不与其他工作量强行计算。不把 stage 编号视为单调加速，也不把局部速度推广为模型吞吐。
