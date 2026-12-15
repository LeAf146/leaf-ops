# AddRMSNorm：逐步优化 benchmark

依据仓库现有 RTX 4090 / SM89 结果计算；未重跑 GPU、未补测。每个阶段都列入总览，N/A 表示无目标硬件实测、缺等价基线或任务不可直接比较，不是零分。

**统一公式**：同配置加速比 = baseline median_ms / current median_ms；score = 100 × 加速比。汇总 = 固定共同配置集上加速比的几何均值，汇总分 = 100 × 几何均值。各配置等权，使用文件保存的中位数（PyTorch median 对偶数样本取下中位数），不重算平均值、不拼接历史运行、不选择最佳样本。绝对时间由 ms × 1000 转为 μs；时间/比率保留三位，分数一位，计算使用未舍入原值。

**组间不可排名**：普通算子以 step0 为 100 分；融合以已有同任务 unfused 为基线；compile 以 eager 为基线。不同任务组的 200 分不代表相同绝对性能，也不合成全算子总分。数字仅描述本测试集的热输入 CUDA Graph 内 GPU kernel/链路时间，排除首次编译和 Python 发射开销，不是模型端到端吞吐；微小差异未做显著性检验，不能据胜出数认定稳定收益。

## 每步总览

| 阶段 | 优化 / 内容 | 评分组 | 覆盖数 | 几何均值加速比 | 分数 | 范围 / 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| step0_naive_3kernel | 朴素三 kernel | A | 30/30 | 1.000× | 100.0 | 仅默认路径 |
| step1_add_sumsq | add + sumsq 融合 | A | 30/30 | 1.243× | 124.3 | 仅默认路径 |
| step2_fused_two_pass | 单 kernel 两趟 | A | 30/30 | 1.362× | 136.2 | 仅默认路径 |
| step3_vector_policy | 向量化 / 策略 | A | 30/30 | 1.880× | 188.0 | 仅默认路径 |
| step4a_register_resident | 寄存器整行驻留 | A | 30/30 | 1.245× | 124.5 | 仅默认路径 |
| step4b_shared_resident | shared 整行驻留 | A | 30/30 | 1.662× | 166.2 | 仅默认路径 |
| step4c_warp_rows | warp 多行 | A | 30/30 | 0.380× | 38.0 | 仅默认路径 |
| step4d_redundant_warps | 冗余 warp | A | 30/30 | 0.930× | 93.0 | 仅默认原地路径；outplace 不含在本分数 |
| step4e_vector_resident | 向量化 + 寄存器驻留 | A | 30/30 | 1.867× | 186.7 | 仅默认路径 |
| step5_tma_pipeline | TMA 流水 | 未实测 | N/A | N/A | N/A | SM90a 仅编译，无 Hopper 实测；[验证脚本](../tests/AddRMSNorm/validate_tma.py) |
| step6_fp8_quant | Norm + FP8 量化 | B | 30/30 | 2.588× | 258.8 | 仅默认布局 / 整组 H |
| step7_norm_gemm / variant0 | Norm-GEMM SIMT | C | 8/8 | 0.601× | 60.1 | 融合任务；不对普通 step0 评分 |
| step7_norm_gemm / variant1 | Norm-GEMM TF32 WMMA | C | 8/8 | 0.140× | 14.0 | 融合任务；不对普通 step0 评分 |

**未覆盖功能**：A 组不代表 Gemma、policy=1、错位/非连续 stride 的性能；step4d 无屏障 outplace 只有正确性验证。B 组不代表所有尾部/错位路径。step5 标 N/A。精度和硬件状态见 [覆盖说明](README.md#coverage)，outplace 检查见 [benchmark_fusions.py](../tests/AddRMSNorm/benchmark_fusions.py)。

## A. 普通 AddRMSNorm 主线

基线为 step0 三 kernel；FP16/BF16 × M={1,32,1024,8192,65536} × H={2048,4096,7168}，共同 30 配置。仅默认 variant=0、policy=0、Gemma=0、连续对齐、原地接口；输入恢复在 Event 区间外。5 次预热、20 个有效样本。

数据：[all-timings.csv](../tests/AddRMSNorm/results/all-timings.csv), [step4d_redundant_warps-timings.csv](../tests/AddRMSNorm/results/step4d_redundant_warps-timings.csv), [step4e_vector_resident-timings.csv](../tests/AddRMSNorm/results/step4e_vector_resident-timings.csv)。计时脚本：[validation.py](../tests/AddRMSNorm/validation.py)。

固定共同配置集：下表全部 30 个配置，每种实现均使用这一集合；不按配置择优。胜出指未四舍五入的加速比 > 1，显示为 1.000× 时也可能有微小差异。

| 实现 / 固定策略 | 覆盖数 | 几何均值加速比 | 分数 | 最差 | 最好 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step0_naive_3kernel | 30/30 | 1.000× | 100.0 | 1.000× | 1.000× | 0/30 |
| step1_add_sumsq | 30/30 | 1.243× | 124.3 | 1.000× | 1.593× | 29/30 |
| step2_fused_two_pass | 30/30 | 1.362× | 136.2 | 0.700× | 1.889× | 29/30 |
| step3_vector_policy | 30/30 | 1.880× | 188.0 | 1.263× | 3.250× | 30/30 |
| step4a_register_resident | 30/30 | 1.245× | 124.5 | 0.886× | 1.889× | 24/30 |
| step4b_shared_resident | 30/30 | 1.662× | 166.2 | 1.122× | 2.600× | 30/30 |
| step4c_warp_rows | 30/30 | 0.380× | 38.0 | 0.222× | 0.895× | 0/30 |
| step4d_redundant_warps | 30/30 | 0.930× | 93.0 | 0.589× | 1.493× | 12/30 |
| step4e_vector_resident | 30/30 | 1.867× | 186.7 | 1.278× | 3.000× | 30/30 |

### 完整逐配置数据

| 实现 | dtype | m | h | 基线 μs | 本步 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| step0_naive_3kernel | BF16 | 1 | 2048 | 7.168 | 7.168 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 1 | 4096 | 10.240 | 10.240 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 1 | 7168 | 13.312 | 13.312 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 32 | 2048 | 8.192 | 8.192 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 32 | 4096 | 10.240 | 10.240 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 32 | 7168 | 13.312 | 13.312 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 1024 | 2048 | 17.408 | 17.408 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 1024 | 4096 | 27.648 | 27.648 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 1024 | 7168 | 44.032 | 44.032 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 8192 | 2048 | 108.544 | 108.544 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 8192 | 4096 | 438.272 | 438.272 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 8192 | 7168 | 783.360 | 783.360 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 65536 | 2048 | 1755.136 | 1755.136 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 65536 | 4096 | 3489.792 | 3489.792 | 1.000× | 100.0 |
| step0_naive_3kernel | BF16 | 65536 | 7168 | 6089.728 | 6089.728 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 1 | 2048 | 6.144 | 6.144 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 1 | 4096 | 9.216 | 9.216 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 1 | 7168 | 12.288 | 12.288 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 32 | 2048 | 7.168 | 7.168 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 32 | 4096 | 9.216 | 9.216 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 32 | 7168 | 12.288 | 12.288 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 1024 | 2048 | 15.360 | 15.360 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 1024 | 4096 | 25.600 | 25.600 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 1024 | 7168 | 39.936 | 39.936 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 8192 | 2048 | 103.424 | 103.424 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 8192 | 4096 | 435.200 | 435.200 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 8192 | 7168 | 781.312 | 781.312 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 65536 | 2048 | 1755.136 | 1755.136 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 65536 | 4096 | 3488.768 | 3488.768 | 1.000× | 100.0 |
| step0_naive_3kernel | FP16 | 65536 | 7168 | 6090.752 | 6090.752 | 1.000× | 100.0 |
| step1_add_sumsq | BF16 | 1 | 2048 | 7.168 | 6.144 | 1.167× | 116.7 |
| step1_add_sumsq | BF16 | 1 | 4096 | 10.240 | 8.192 | 1.250× | 125.0 |
| step1_add_sumsq | BF16 | 1 | 7168 | 13.312 | 11.264 | 1.182× | 118.2 |
| step1_add_sumsq | BF16 | 32 | 2048 | 8.192 | 6.144 | 1.333× | 133.3 |
| step1_add_sumsq | BF16 | 32 | 4096 | 10.240 | 8.192 | 1.250× | 125.0 |
| step1_add_sumsq | BF16 | 32 | 7168 | 13.312 | 11.264 | 1.182× | 118.2 |
| step1_add_sumsq | BF16 | 1024 | 2048 | 17.408 | 11.264 | 1.545× | 154.5 |
| step1_add_sumsq | BF16 | 1024 | 4096 | 27.648 | 17.408 | 1.588× | 158.8 |
| step1_add_sumsq | BF16 | 1024 | 7168 | 44.032 | 27.648 | 1.593× | 159.3 |
| step1_add_sumsq | BF16 | 8192 | 2048 | 108.544 | 78.848 | 1.377× | 137.7 |
| step1_add_sumsq | BF16 | 8192 | 4096 | 438.272 | 384.000 | 1.141× | 114.1 |
| step1_add_sumsq | BF16 | 8192 | 7168 | 783.360 | 655.360 | 1.195× | 119.5 |
| step1_add_sumsq | BF16 | 65536 | 2048 | 1755.136 | 1461.248 | 1.201× | 120.1 |
| step1_add_sumsq | BF16 | 65536 | 4096 | 3489.792 | 2911.232 | 1.199× | 119.9 |
| step1_add_sumsq | BF16 | 65536 | 7168 | 6089.728 | 5124.096 | 1.188× | 118.8 |
| step1_add_sumsq | FP16 | 1 | 2048 | 6.144 | 6.144 | 1.000× | 100.0 |
| step1_add_sumsq | FP16 | 1 | 4096 | 9.216 | 8.192 | 1.125× | 112.5 |
| step1_add_sumsq | FP16 | 1 | 7168 | 12.288 | 11.264 | 1.091× | 109.1 |
| step1_add_sumsq | FP16 | 32 | 2048 | 7.168 | 6.144 | 1.167× | 116.7 |
| step1_add_sumsq | FP16 | 32 | 4096 | 9.216 | 8.192 | 1.125× | 112.5 |
| step1_add_sumsq | FP16 | 32 | 7168 | 12.288 | 11.264 | 1.091× | 109.1 |
| step1_add_sumsq | FP16 | 1024 | 2048 | 15.360 | 11.264 | 1.364× | 136.4 |
| step1_add_sumsq | FP16 | 1024 | 4096 | 25.600 | 17.408 | 1.471× | 147.1 |
| step1_add_sumsq | FP16 | 1024 | 7168 | 39.936 | 26.624 | 1.500× | 150.0 |
| step1_add_sumsq | FP16 | 8192 | 2048 | 103.424 | 78.848 | 1.312× | 131.2 |
| step1_add_sumsq | FP16 | 8192 | 4096 | 435.200 | 384.000 | 1.133× | 113.3 |
| step1_add_sumsq | FP16 | 8192 | 7168 | 781.312 | 655.360 | 1.192× | 119.2 |
| step1_add_sumsq | FP16 | 65536 | 2048 | 1755.136 | 1462.272 | 1.200× | 120.0 |
| step1_add_sumsq | FP16 | 65536 | 4096 | 3488.768 | 2910.208 | 1.199× | 119.9 |
| step1_add_sumsq | FP16 | 65536 | 7168 | 6090.752 | 5128.192 | 1.188× | 118.8 |
| step2_fused_two_pass | BF16 | 1 | 2048 | 7.168 | 5.120 | 1.400× | 140.0 |
| step2_fused_two_pass | BF16 | 1 | 4096 | 10.240 | 7.168 | 1.429× | 142.9 |
| step2_fused_two_pass | BF16 | 1 | 7168 | 13.312 | 10.240 | 1.300× | 130.0 |
| step2_fused_two_pass | BF16 | 32 | 2048 | 8.192 | 5.120 | 1.600× | 160.0 |
| step2_fused_two_pass | BF16 | 32 | 4096 | 10.240 | 7.168 | 1.429× | 142.9 |
| step2_fused_two_pass | BF16 | 32 | 7168 | 13.312 | 10.240 | 1.300× | 130.0 |
| step2_fused_two_pass | BF16 | 1024 | 2048 | 17.408 | 9.216 | 1.889× | 188.9 |
| step2_fused_two_pass | BF16 | 1024 | 4096 | 27.648 | 16.384 | 1.688× | 168.8 |
| step2_fused_two_pass | BF16 | 1024 | 7168 | 44.032 | 26.624 | 1.654× | 165.4 |
| step2_fused_two_pass | BF16 | 8192 | 2048 | 108.544 | 94.208 | 1.152× | 115.2 |
| step2_fused_two_pass | BF16 | 8192 | 4096 | 438.272 | 313.344 | 1.399× | 139.9 |
| step2_fused_two_pass | BF16 | 8192 | 7168 | 783.360 | 539.648 | 1.452× | 145.2 |
| step2_fused_two_pass | BF16 | 65536 | 2048 | 1755.136 | 1244.160 | 1.411× | 141.1 |
| step2_fused_two_pass | BF16 | 65536 | 4096 | 3489.792 | 2513.920 | 1.388× | 138.8 |
| step2_fused_two_pass | BF16 | 65536 | 7168 | 6089.728 | 4426.752 | 1.376× | 137.6 |
| step2_fused_two_pass | FP16 | 1 | 2048 | 6.144 | 5.120 | 1.200× | 120.0 |
| step2_fused_two_pass | FP16 | 1 | 4096 | 9.216 | 8.192 | 1.125× | 112.5 |
| step2_fused_two_pass | FP16 | 1 | 7168 | 12.288 | 10.240 | 1.200× | 120.0 |
| step2_fused_two_pass | FP16 | 32 | 2048 | 7.168 | 10.240 | 0.700× | 70.0 |
| step2_fused_two_pass | FP16 | 32 | 4096 | 9.216 | 7.168 | 1.286× | 128.6 |
| step2_fused_two_pass | FP16 | 32 | 7168 | 12.288 | 10.240 | 1.200× | 120.0 |
| step2_fused_two_pass | FP16 | 1024 | 2048 | 15.360 | 9.216 | 1.667× | 166.7 |
| step2_fused_two_pass | FP16 | 1024 | 4096 | 25.600 | 16.384 | 1.562× | 156.2 |
| step2_fused_two_pass | FP16 | 1024 | 7168 | 39.936 | 26.624 | 1.500× | 150.0 |
| step2_fused_two_pass | FP16 | 8192 | 2048 | 103.424 | 94.208 | 1.098× | 109.8 |
| step2_fused_two_pass | FP16 | 8192 | 4096 | 435.200 | 313.344 | 1.389× | 138.9 |
| step2_fused_two_pass | FP16 | 8192 | 7168 | 781.312 | 538.624 | 1.451× | 145.1 |
| step2_fused_two_pass | FP16 | 65536 | 2048 | 1755.136 | 1240.064 | 1.415× | 141.5 |
| step2_fused_two_pass | FP16 | 65536 | 4096 | 3488.768 | 2507.776 | 1.391× | 139.1 |
| step2_fused_two_pass | FP16 | 65536 | 7168 | 6090.752 | 4423.680 | 1.377× | 137.7 |
| step3_vector_policy | BF16 | 1 | 2048 | 7.168 | 4.096 | 1.750× | 175.0 |
| step3_vector_policy | BF16 | 1 | 4096 | 10.240 | 4.160 | 2.462× | 246.2 |
| step3_vector_policy | BF16 | 1 | 7168 | 13.312 | 4.224 | 3.152× | 315.2 |
| step3_vector_policy | BF16 | 32 | 2048 | 8.192 | 6.144 | 1.333× | 133.3 |
| step3_vector_policy | BF16 | 32 | 4096 | 10.240 | 4.480 | 2.286× | 228.6 |
| step3_vector_policy | BF16 | 32 | 7168 | 13.312 | 4.096 | 3.250× | 325.0 |
| step3_vector_policy | BF16 | 1024 | 2048 | 17.408 | 7.168 | 2.429× | 242.9 |
| step3_vector_policy | BF16 | 1024 | 4096 | 27.648 | 11.264 | 2.455× | 245.5 |
| step3_vector_policy | BF16 | 1024 | 7168 | 44.032 | 17.408 | 2.529× | 252.9 |
| step3_vector_policy | BF16 | 8192 | 2048 | 108.544 | 81.920 | 1.325× | 132.5 |
| step3_vector_policy | BF16 | 8192 | 4096 | 438.272 | 295.936 | 1.481× | 148.1 |
| step3_vector_policy | BF16 | 8192 | 7168 | 783.360 | 537.600 | 1.457× | 145.7 |
| step3_vector_policy | BF16 | 65536 | 2048 | 1755.136 | 1221.632 | 1.437× | 143.7 |
| step3_vector_policy | BF16 | 65536 | 4096 | 3489.792 | 2475.008 | 1.410× | 141.0 |
| step3_vector_policy | BF16 | 65536 | 7168 | 6089.728 | 4356.096 | 1.398× | 139.8 |
| step3_vector_policy | FP16 | 1 | 2048 | 6.144 | 4.160 | 1.477× | 147.7 |
| step3_vector_policy | FP16 | 1 | 4096 | 9.216 | 4.288 | 2.149× | 214.9 |
| step3_vector_policy | FP16 | 1 | 7168 | 12.288 | 4.096 | 3.000× | 300.0 |
| step3_vector_policy | FP16 | 32 | 2048 | 7.168 | 4.096 | 1.750× | 175.0 |
| step3_vector_policy | FP16 | 32 | 4096 | 9.216 | 3.840 | 2.400× | 240.0 |
| step3_vector_policy | FP16 | 32 | 7168 | 12.288 | 4.096 | 3.000× | 300.0 |
| step3_vector_policy | FP16 | 1024 | 2048 | 15.360 | 7.168 | 2.143× | 214.3 |
| step3_vector_policy | FP16 | 1024 | 4096 | 25.600 | 11.264 | 2.273× | 227.3 |
| step3_vector_policy | FP16 | 1024 | 7168 | 39.936 | 17.408 | 2.294× | 229.4 |
| step3_vector_policy | FP16 | 8192 | 2048 | 103.424 | 81.920 | 1.263× | 126.3 |
| step3_vector_policy | FP16 | 8192 | 4096 | 435.200 | 296.960 | 1.466× | 146.6 |
| step3_vector_policy | FP16 | 8192 | 7168 | 781.312 | 537.600 | 1.453× | 145.3 |
| step3_vector_policy | FP16 | 65536 | 2048 | 1755.136 | 1220.608 | 1.438× | 143.8 |
| step3_vector_policy | FP16 | 65536 | 4096 | 3488.768 | 2473.984 | 1.410× | 141.0 |
| step3_vector_policy | FP16 | 65536 | 7168 | 6090.752 | 4347.904 | 1.401× | 140.1 |
| step4a_register_resident | BF16 | 1 | 2048 | 7.168 | 5.120 | 1.400× | 140.0 |
| step4a_register_resident | BF16 | 1 | 4096 | 10.240 | 7.168 | 1.429× | 142.9 |
| step4a_register_resident | BF16 | 1 | 7168 | 13.312 | 10.240 | 1.300× | 130.0 |
| step4a_register_resident | BF16 | 32 | 2048 | 8.192 | 5.120 | 1.600× | 160.0 |
| step4a_register_resident | BF16 | 32 | 4096 | 10.240 | 7.168 | 1.429× | 142.9 |
| step4a_register_resident | BF16 | 32 | 7168 | 13.312 | 10.240 | 1.300× | 130.0 |
| step4a_register_resident | BF16 | 1024 | 2048 | 17.408 | 9.216 | 1.889× | 188.9 |
| step4a_register_resident | BF16 | 1024 | 4096 | 27.648 | 18.432 | 1.500× | 150.0 |
| step4a_register_resident | BF16 | 1024 | 7168 | 44.032 | 45.056 | 0.977× | 97.7 |
| step4a_register_resident | BF16 | 8192 | 2048 | 108.544 | 98.304 | 1.104× | 110.4 |
| step4a_register_resident | BF16 | 8192 | 4096 | 438.272 | 361.472 | 1.212× | 121.2 |
| step4a_register_resident | BF16 | 8192 | 7168 | 783.360 | 783.360 | 1.000× | 100.0 |
| step4a_register_resident | BF16 | 65536 | 2048 | 1755.136 | 1242.112 | 1.413× | 141.3 |
| step4a_register_resident | BF16 | 65536 | 4096 | 3489.792 | 2746.368 | 1.271× | 127.1 |
| step4a_register_resident | BF16 | 65536 | 7168 | 6089.728 | 6242.304 | 0.976× | 97.6 |
| step4a_register_resident | FP16 | 1 | 2048 | 6.144 | 5.120 | 1.200× | 120.0 |
| step4a_register_resident | FP16 | 1 | 4096 | 9.216 | 7.168 | 1.286× | 128.6 |
| step4a_register_resident | FP16 | 1 | 7168 | 12.288 | 10.240 | 1.200× | 120.0 |
| step4a_register_resident | FP16 | 32 | 2048 | 7.168 | 5.120 | 1.400× | 140.0 |
| step4a_register_resident | FP16 | 32 | 4096 | 9.216 | 7.168 | 1.286× | 128.6 |
| step4a_register_resident | FP16 | 32 | 7168 | 12.288 | 10.240 | 1.200× | 120.0 |
| step4a_register_resident | FP16 | 1024 | 2048 | 15.360 | 9.216 | 1.667× | 166.7 |
| step4a_register_resident | FP16 | 1024 | 4096 | 25.600 | 23.552 | 1.087× | 108.7 |
| step4a_register_resident | FP16 | 1024 | 7168 | 39.936 | 45.056 | 0.886× | 88.6 |
| step4a_register_resident | FP16 | 8192 | 2048 | 103.424 | 97.280 | 1.063× | 106.3 |
| step4a_register_resident | FP16 | 8192 | 4096 | 435.200 | 361.472 | 1.204× | 120.4 |
| step4a_register_resident | FP16 | 8192 | 7168 | 781.312 | 784.384 | 0.996× | 99.6 |
| step4a_register_resident | FP16 | 65536 | 2048 | 1755.136 | 1241.088 | 1.414× | 141.4 |
| step4a_register_resident | FP16 | 65536 | 4096 | 3488.768 | 2738.176 | 1.274× | 127.4 |
| step4a_register_resident | FP16 | 65536 | 7168 | 6090.752 | 6243.328 | 0.976× | 97.6 |
| step4b_shared_resident | BF16 | 1 | 2048 | 7.168 | 4.096 | 1.750× | 175.0 |
| step4b_shared_resident | BF16 | 1 | 4096 | 10.240 | 6.144 | 1.667× | 166.7 |
| step4b_shared_resident | BF16 | 1 | 7168 | 13.312 | 6.144 | 2.167× | 216.7 |
| step4b_shared_resident | BF16 | 32 | 2048 | 8.192 | 5.120 | 1.600× | 160.0 |
| step4b_shared_resident | BF16 | 32 | 4096 | 10.240 | 4.096 | 2.500× | 250.0 |
| step4b_shared_resident | BF16 | 32 | 7168 | 13.312 | 5.120 | 2.600× | 260.0 |
| step4b_shared_resident | BF16 | 1024 | 2048 | 17.408 | 9.216 | 1.889× | 188.9 |
| step4b_shared_resident | BF16 | 1024 | 4096 | 27.648 | 15.360 | 1.800× | 180.0 |
| step4b_shared_resident | BF16 | 1024 | 7168 | 44.032 | 24.576 | 1.792× | 179.2 |
| step4b_shared_resident | BF16 | 8192 | 2048 | 108.544 | 93.184 | 1.165× | 116.5 |
| step4b_shared_resident | BF16 | 8192 | 4096 | 438.272 | 315.392 | 1.390× | 139.0 |
| step4b_shared_resident | BF16 | 8192 | 7168 | 783.360 | 545.856 | 1.435× | 143.5 |
| step4b_shared_resident | BF16 | 65536 | 2048 | 1755.136 | 1242.112 | 1.413× | 141.3 |
| step4b_shared_resident | BF16 | 65536 | 4096 | 3489.792 | 2509.824 | 1.390× | 139.0 |
| step4b_shared_resident | BF16 | 65536 | 7168 | 6089.728 | 4422.944 | 1.377× | 137.7 |
| step4b_shared_resident | FP16 | 1 | 2048 | 6.144 | 4.128 | 1.488× | 148.8 |
| step4b_shared_resident | FP16 | 1 | 4096 | 9.216 | 5.120 | 1.800× | 180.0 |
| step4b_shared_resident | FP16 | 1 | 7168 | 12.288 | 5.120 | 2.400× | 240.0 |
| step4b_shared_resident | FP16 | 32 | 2048 | 7.168 | 4.096 | 1.750× | 175.0 |
| step4b_shared_resident | FP16 | 32 | 4096 | 9.216 | 4.096 | 2.250× | 225.0 |
| step4b_shared_resident | FP16 | 32 | 7168 | 12.288 | 5.120 | 2.400× | 240.0 |
| step4b_shared_resident | FP16 | 1024 | 2048 | 15.360 | 9.216 | 1.667× | 166.7 |
| step4b_shared_resident | FP16 | 1024 | 4096 | 25.600 | 15.360 | 1.667× | 166.7 |
| step4b_shared_resident | FP16 | 1024 | 7168 | 39.936 | 24.576 | 1.625× | 162.5 |
| step4b_shared_resident | FP16 | 8192 | 2048 | 103.424 | 92.160 | 1.122× | 112.2 |
| step4b_shared_resident | FP16 | 8192 | 4096 | 435.200 | 313.344 | 1.389× | 138.9 |
| step4b_shared_resident | FP16 | 8192 | 7168 | 781.312 | 549.888 | 1.421× | 142.1 |
| step4b_shared_resident | FP16 | 65536 | 2048 | 1755.136 | 1236.992 | 1.419× | 141.9 |
| step4b_shared_resident | FP16 | 65536 | 4096 | 3488.768 | 2508.800 | 1.391× | 139.1 |
| step4b_shared_resident | FP16 | 65536 | 7168 | 6090.752 | 4421.632 | 1.377× | 137.7 |
| step4c_warp_rows | BF16 | 1 | 2048 | 7.168 | 17.408 | 0.412× | 41.2 |
| step4c_warp_rows | BF16 | 1 | 4096 | 10.240 | 31.744 | 0.323× | 32.3 |
| step4c_warp_rows | BF16 | 1 | 7168 | 13.312 | 55.296 | 0.241× | 24.1 |
| step4c_warp_rows | BF16 | 32 | 2048 | 8.192 | 17.408 | 0.471× | 47.1 |
| step4c_warp_rows | BF16 | 32 | 4096 | 10.240 | 31.744 | 0.323× | 32.3 |
| step4c_warp_rows | BF16 | 32 | 7168 | 13.312 | 55.296 | 0.241× | 24.1 |
| step4c_warp_rows | BF16 | 1024 | 2048 | 17.408 | 19.456 | 0.895× | 89.5 |
| step4c_warp_rows | BF16 | 1024 | 4096 | 27.648 | 32.768 | 0.844× | 84.4 |
| step4c_warp_rows | BF16 | 1024 | 7168 | 44.032 | 56.320 | 0.782× | 78.2 |
| step4c_warp_rows | BF16 | 8192 | 2048 | 108.544 | 173.056 | 0.627× | 62.7 |
| step4c_warp_rows | BF16 | 8192 | 4096 | 438.272 | 1423.648 | 0.308× | 30.8 |
| step4c_warp_rows | BF16 | 8192 | 7168 | 783.360 | 3235.840 | 0.242× | 24.2 |
| step4c_warp_rows | BF16 | 65536 | 2048 | 1755.136 | 5045.248 | 0.348× | 34.8 |
| step4c_warp_rows | BF16 | 65536 | 4096 | 3489.792 | 11592.704 | 0.301× | 30.1 |
| step4c_warp_rows | BF16 | 65536 | 7168 | 6089.728 | 26001.696 | 0.234× | 23.4 |
| step4c_warp_rows | FP16 | 1 | 2048 | 6.144 | 17.408 | 0.353× | 35.3 |
| step4c_warp_rows | FP16 | 1 | 4096 | 9.216 | 31.744 | 0.290× | 29.0 |
| step4c_warp_rows | FP16 | 1 | 7168 | 12.288 | 55.296 | 0.222× | 22.2 |
| step4c_warp_rows | FP16 | 32 | 2048 | 7.168 | 17.408 | 0.412× | 41.2 |
| step4c_warp_rows | FP16 | 32 | 4096 | 9.216 | 31.744 | 0.290× | 29.0 |
| step4c_warp_rows | FP16 | 32 | 7168 | 12.288 | 55.296 | 0.222× | 22.2 |
| step4c_warp_rows | FP16 | 1024 | 2048 | 15.360 | 18.784 | 0.818× | 81.8 |
| step4c_warp_rows | FP16 | 1024 | 4096 | 25.600 | 32.768 | 0.781× | 78.1 |
| step4c_warp_rows | FP16 | 1024 | 7168 | 39.936 | 56.320 | 0.709× | 70.9 |
| step4c_warp_rows | FP16 | 8192 | 2048 | 103.424 | 174.080 | 0.594× | 59.4 |
| step4c_warp_rows | FP16 | 8192 | 4096 | 435.200 | 1405.952 | 0.310× | 31.0 |
| step4c_warp_rows | FP16 | 8192 | 7168 | 781.312 | 3231.744 | 0.242× | 24.2 |
| step4c_warp_rows | FP16 | 65536 | 2048 | 1755.136 | 4917.248 | 0.357× | 35.7 |
| step4c_warp_rows | FP16 | 65536 | 4096 | 3488.768 | 11604.992 | 0.301× | 30.1 |
| step4c_warp_rows | FP16 | 65536 | 7168 | 6090.752 | 26000.383 | 0.234× | 23.4 |
| step4d_redundant_warps | BF16 | 1 | 2048 | 7.168 | 7.232 | 0.991× | 99.1 |
| step4d_redundant_warps | BF16 | 1 | 4096 | 10.240 | 12.288 | 0.833× | 83.3 |
| step4d_redundant_warps | BF16 | 1 | 7168 | 13.312 | 20.480 | 0.650× | 65.0 |
| step4d_redundant_warps | BF16 | 32 | 2048 | 8.192 | 8.032 | 1.020× | 102.0 |
| step4d_redundant_warps | BF16 | 32 | 4096 | 10.240 | 12.288 | 0.833× | 83.3 |
| step4d_redundant_warps | BF16 | 32 | 7168 | 13.312 | 20.480 | 0.650× | 65.0 |
| step4d_redundant_warps | BF16 | 1024 | 2048 | 17.408 | 14.336 | 1.214× | 121.4 |
| step4d_redundant_warps | BF16 | 1024 | 4096 | 27.648 | 29.696 | 0.931× | 93.1 |
| step4d_redundant_warps | BF16 | 1024 | 7168 | 44.032 | 74.752 | 0.589× | 58.9 |
| step4d_redundant_warps | BF16 | 8192 | 2048 | 108.544 | 133.120 | 0.815× | 81.5 |
| step4d_redundant_warps | BF16 | 8192 | 4096 | 438.272 | 354.304 | 1.237× | 123.7 |
| step4d_redundant_warps | BF16 | 8192 | 7168 | 783.360 | 803.840 | 0.975× | 97.5 |
| step4d_redundant_warps | BF16 | 65536 | 2048 | 1755.136 | 1175.552 | 1.493× | 149.3 |
| step4d_redundant_warps | BF16 | 65536 | 4096 | 3489.792 | 2680.832 | 1.302× | 130.2 |
| step4d_redundant_warps | BF16 | 65536 | 7168 | 6089.728 | 5851.136 | 1.041× | 104.1 |
| step4d_redundant_warps | FP16 | 1 | 2048 | 6.144 | 7.168 | 0.857× | 85.7 |
| step4d_redundant_warps | FP16 | 1 | 4096 | 9.216 | 12.288 | 0.750× | 75.0 |
| step4d_redundant_warps | FP16 | 1 | 7168 | 12.288 | 19.456 | 0.632× | 63.2 |
| step4d_redundant_warps | FP16 | 32 | 2048 | 7.168 | 7.168 | 1.000× | 100.0 |
| step4d_redundant_warps | FP16 | 32 | 4096 | 9.216 | 11.264 | 0.818× | 81.8 |
| step4d_redundant_warps | FP16 | 32 | 7168 | 12.288 | 19.456 | 0.632× | 63.2 |
| step4d_redundant_warps | FP16 | 1024 | 2048 | 15.360 | 13.312 | 1.154× | 115.4 |
| step4d_redundant_warps | FP16 | 1024 | 4096 | 25.600 | 26.624 | 0.962× | 96.2 |
| step4d_redundant_warps | FP16 | 1024 | 7168 | 39.936 | 67.808 | 0.589× | 58.9 |
| step4d_redundant_warps | FP16 | 8192 | 2048 | 103.424 | 130.048 | 0.795× | 79.5 |
| step4d_redundant_warps | FP16 | 8192 | 4096 | 435.200 | 344.064 | 1.265× | 126.5 |
| step4d_redundant_warps | FP16 | 8192 | 7168 | 781.312 | 754.688 | 1.035× | 103.5 |
| step4d_redundant_warps | FP16 | 65536 | 2048 | 1755.136 | 1175.552 | 1.493× | 149.3 |
| step4d_redundant_warps | FP16 | 65536 | 4096 | 3488.768 | 2683.904 | 1.300× | 130.0 |
| step4d_redundant_warps | FP16 | 65536 | 7168 | 6090.752 | 5860.352 | 1.039× | 103.9 |
| step4e_vector_resident | BF16 | 1 | 2048 | 7.168 | 4.128 | 1.736× | 173.6 |
| step4e_vector_resident | BF16 | 1 | 4096 | 10.240 | 4.256 | 2.406× | 240.6 |
| step4e_vector_resident | BF16 | 1 | 7168 | 13.312 | 5.120 | 2.600× | 260.0 |
| step4e_vector_resident | BF16 | 32 | 2048 | 8.192 | 4.096 | 2.000× | 200.0 |
| step4e_vector_resident | BF16 | 32 | 4096 | 10.240 | 4.096 | 2.500× | 250.0 |
| step4e_vector_resident | BF16 | 32 | 7168 | 13.312 | 5.120 | 2.600× | 260.0 |
| step4e_vector_resident | BF16 | 1024 | 2048 | 17.408 | 8.192 | 2.125× | 212.5 |
| step4e_vector_resident | BF16 | 1024 | 4096 | 27.648 | 12.288 | 2.250× | 225.0 |
| step4e_vector_resident | BF16 | 1024 | 7168 | 44.032 | 18.432 | 2.389× | 238.9 |
| step4e_vector_resident | BF16 | 8192 | 2048 | 108.544 | 81.920 | 1.325× | 132.5 |
| step4e_vector_resident | BF16 | 8192 | 4096 | 438.272 | 297.056 | 1.475× | 147.5 |
| step4e_vector_resident | BF16 | 8192 | 7168 | 783.360 | 538.624 | 1.454× | 145.4 |
| step4e_vector_resident | BF16 | 65536 | 2048 | 1755.136 | 1222.656 | 1.436× | 143.6 |
| step4e_vector_resident | BF16 | 65536 | 4096 | 3489.792 | 2471.936 | 1.412× | 141.2 |
| step4e_vector_resident | BF16 | 65536 | 7168 | 6089.728 | 4326.400 | 1.408× | 140.8 |
| step4e_vector_resident | FP16 | 1 | 2048 | 6.144 | 4.096 | 1.500× | 150.0 |
| step4e_vector_resident | FP16 | 1 | 4096 | 9.216 | 4.096 | 2.250× | 225.0 |
| step4e_vector_resident | FP16 | 1 | 7168 | 12.288 | 4.384 | 2.803× | 280.3 |
| step4e_vector_resident | FP16 | 32 | 2048 | 7.168 | 4.096 | 1.750× | 175.0 |
| step4e_vector_resident | FP16 | 32 | 4096 | 9.216 | 4.096 | 2.250× | 225.0 |
| step4e_vector_resident | FP16 | 32 | 7168 | 12.288 | 4.096 | 3.000× | 300.0 |
| step4e_vector_resident | FP16 | 1024 | 2048 | 15.360 | 7.168 | 2.143× | 214.3 |
| step4e_vector_resident | FP16 | 1024 | 4096 | 25.600 | 11.264 | 2.273× | 227.3 |
| step4e_vector_resident | FP16 | 1024 | 7168 | 39.936 | 16.384 | 2.437× | 243.7 |
| step4e_vector_resident | FP16 | 8192 | 2048 | 103.424 | 80.896 | 1.278× | 127.8 |
| step4e_vector_resident | FP16 | 8192 | 4096 | 435.200 | 295.136 | 1.475× | 147.5 |
| step4e_vector_resident | FP16 | 8192 | 7168 | 781.312 | 534.528 | 1.462× | 146.2 |
| step4e_vector_resident | FP16 | 65536 | 2048 | 1755.136 | 1216.512 | 1.443× | 144.3 |
| step4e_vector_resident | FP16 | 65536 | 4096 | 3488.768 | 2472.960 | 1.411× | 141.1 |
| step4e_vector_resident | FP16 | 65536 | 7168 | 6090.752 | 4330.496 | 1.406× | 140.6 |

## B. step6：Norm + FP8 量化融合

等价任务基线为本项目 step3 Norm + PyTorch group128 量化链，包含 FP8 与转置 scale 输出；不是普通 Norm 的 step0。30 个共同配置；输入恢复在计时区间外，5 次预热、20 样本。现有量化结果有明显抖动，保留全部配置和负收益，不删异常形状。

数据：[quant-timings.json](../tests/AddRMSNorm/results/quant-timings.json)。计时脚本：[benchmark_fusions.py](../tests/AddRMSNorm/benchmark_fusions.py)。

固定共同配置集：下表全部 30 个配置，每种实现均使用这一集合；不按配置择优。胜出指未四舍五入的加速比 > 1，显示为 1.000× 时也可能有微小差异。

| 实现 / 固定策略 | 覆盖数 | 几何均值加速比 | 分数 | 最差 | 最好 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| step6_fp8_quant | 30/30 | 2.588× | 258.8 | 0.765× | 4.315× | 29/30 |

### 完整逐配置数据

| 实现 | dtype | m | h | 基线 μs | 本步 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| step6_fp8_quant | BF16 | 1 | 2048 | 13.312 | 6.144 | 2.167× | 216.7 |
| step6_fp8_quant | BF16 | 1 | 4096 | 13.312 | 17.408 | 0.765× | 76.5 |
| step6_fp8_quant | BF16 | 1 | 7168 | 14.336 | 13.312 | 1.077× | 107.7 |
| step6_fp8_quant | BF16 | 32 | 2048 | 14.336 | 6.144 | 2.333× | 233.3 |
| step6_fp8_quant | BF16 | 32 | 4096 | 15.360 | 9.216 | 1.667× | 166.7 |
| step6_fp8_quant | BF16 | 32 | 7168 | 16.384 | 13.312 | 1.231× | 123.1 |
| step6_fp8_quant | BF16 | 1024 | 2048 | 36.864 | 13.312 | 2.769× | 276.9 |
| step6_fp8_quant | BF16 | 1024 | 4096 | 61.440 | 22.528 | 2.727× | 272.7 |
| step6_fp8_quant | BF16 | 1024 | 7168 | 110.592 | 36.864 | 3.000× | 300.0 |
| step6_fp8_quant | BF16 | 8192 | 2048 | 589.824 | 138.240 | 4.267× | 426.7 |
| step6_fp8_quant | BF16 | 8192 | 4096 | 1456.128 | 357.376 | 4.074× | 407.4 |
| step6_fp8_quant | BF16 | 8192 | 7168 | 2540.544 | 609.280 | 4.170× | 417.0 |
| step6_fp8_quant | BF16 | 65536 | 2048 | 5734.400 | 1340.416 | 4.278× | 427.8 |
| step6_fp8_quant | BF16 | 65536 | 4096 | 11460.608 | 2675.712 | 4.283× | 428.3 |
| step6_fp8_quant | BF16 | 65536 | 7168 | 20046.848 | 4705.280 | 4.261× | 426.1 |
| step6_fp8_quant | FP16 | 1 | 2048 | 12.288 | 6.144 | 2.000× | 200.0 |
| step6_fp8_quant | FP16 | 1 | 4096 | 12.288 | 8.192 | 1.500× | 150.0 |
| step6_fp8_quant | FP16 | 1 | 7168 | 13.312 | 12.288 | 1.083× | 108.3 |
| step6_fp8_quant | FP16 | 32 | 2048 | 13.312 | 6.144 | 2.167× | 216.7 |
| step6_fp8_quant | FP16 | 32 | 4096 | 13.312 | 8.192 | 1.625× | 162.5 |
| step6_fp8_quant | FP16 | 32 | 7168 | 15.360 | 12.288 | 1.250× | 125.0 |
| step6_fp8_quant | FP16 | 1024 | 2048 | 37.760 | 12.288 | 3.073× | 307.3 |
| step6_fp8_quant | FP16 | 1024 | 4096 | 56.320 | 20.480 | 2.750× | 275.0 |
| step6_fp8_quant | FP16 | 1024 | 7168 | 104.448 | 32.768 | 3.187× | 318.7 |
| step6_fp8_quant | FP16 | 8192 | 2048 | 588.800 | 136.448 | 4.315× | 431.5 |
| step6_fp8_quant | FP16 | 8192 | 4096 | 1452.032 | 354.304 | 4.098× | 409.8 |
| step6_fp8_quant | FP16 | 8192 | 7168 | 2538.496 | 609.280 | 4.166× | 416.6 |
| step6_fp8_quant | FP16 | 65536 | 2048 | 5738.496 | 1333.248 | 4.304× | 430.4 |
| step6_fp8_quant | FP16 | 65536 | 4096 | 11456.512 | 2679.808 | 4.275× | 427.5 |
| step6_fp8_quant | FP16 | 65536 | 7168 | 20048.897 | 4707.328 | 4.259× | 425.9 |

## C. step7：Norm-GEMM 融合

基线为 unfused_fp32_torch（残差先舍入至输入 dtype，FP32 Norm 后 GEMM），中间 Norm 不落地为 BF16/FP16，属于数学折叠契约。variant0=SIMT、variant1=TF32 WMMA 分别评分，允许精度误差，不能解释为与普通低精度中间张量链逐位相同。两种实现共用相同 8 配置，每条配对基线使用其记录内耗时。5 次预热、20 样本。

数据：[gemm-timings.json](../tests/AddRMSNorm/results/gemm-timings.json)。计时脚本：[benchmark_gemm.py](../tests/AddRMSNorm/benchmark_gemm.py), [benchmark_fusions.py](../tests/AddRMSNorm/benchmark_fusions.py)。

固定共同配置集：下表全部 8 个配置，每种实现均使用这一集合；不按配置择优。胜出指未四舍五入的加速比 > 1，显示为 1.000× 时也可能有微小差异。

| 实现 / 固定策略 | 覆盖数 | 几何均值加速比 | 分数 | 最差 | 最好 | 胜出数 |
| --- | --- | --- | --- | --- | --- | --- |
| variant0 | 8/8 | 0.601× | 60.1 | 0.396× | 0.777× | 0/8 |
| variant1 | 8/8 | 0.140× | 14.0 | 0.080× | 0.201× | 0/8 |

### 完整逐配置数据

| 实现 | dtype | m | h | n | 基线 μs | 本步 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| variant0 | BF16 | 1 | 128 | 4096 | 21.504 | 54.272 | 0.396× | 39.6 |
| variant0 | BF16 | 1 | 2048 | 128 | 24.576 | 31.744 | 0.774× | 77.4 |
| variant0 | BF16 | 32 | 4096 | 128 | 36.864 | 61.312 | 0.601× | 60.1 |
| variant0 | BF16 | 1024 | 2048 | 128 | 80.896 | 108.544 | 0.745× | 74.5 |
| variant0 | FP16 | 1 | 128 | 4096 | 21.312 | 52.960 | 0.402× | 40.2 |
| variant0 | FP16 | 1 | 2048 | 128 | 24.576 | 31.616 | 0.777× | 77.7 |
| variant0 | FP16 | 32 | 4096 | 128 | 36.864 | 68.448 | 0.539× | 53.9 |
| variant0 | FP16 | 1024 | 2048 | 128 | 80.896 | 110.592 | 0.731× | 73.1 |
| variant1 | BF16 | 1 | 128 | 4096 | 21.440 | 269.312 | 0.080× | 8.0 |
| variant1 | BF16 | 1 | 2048 | 128 | 24.576 | 138.240 | 0.178× | 17.8 |
| variant1 | BF16 | 32 | 4096 | 128 | 36.864 | 273.408 | 0.135× | 13.5 |
| variant1 | BF16 | 1024 | 2048 | 128 | 80.896 | 405.280 | 0.200× | 20.0 |
| variant1 | FP16 | 1 | 128 | 4096 | 21.504 | 270.272 | 0.080× | 8.0 |
| variant1 | FP16 | 1 | 2048 | 128 | 24.576 | 136.960 | 0.179× | 17.9 |
| variant1 | FP16 | 32 | 4096 | 128 | 36.736 | 270.336 | 0.136× | 13.6 |
| variant1 | FP16 | 1024 | 2048 | 128 | 80.896 | 403.456 | 0.201× | 20.1 |

## D. step7 验证运行附带的全部独立计时

这是独立于 C 组的 32 条验证运行记录，5 次预热、10 样本。该运行未保存成对 unfused 时间，均不评分；即使某形状与 C 重合，也不拼接不同运行基线。

数据：[fusion-validation.json](../tests/AddRMSNorm/results/fusion-validation.json)。脚本：[validate_fusions.py](../tests/AddRMSNorm/validate_fusions.py)。

| dtype | m | h | n | variant | 本步 μs | 基线 μs | 加速比 | 分数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | 1 | 7 | 1 | 0 | 5.408 | N/A | N/A | N/A |
| BF16 | 1 | 7 | 1 | 1 | 4.256 | N/A | N/A | N/A |
| BF16 | 3 | 129 | 33 | 0 | 7.008 | N/A | N/A | N/A |
| BF16 | 3 | 129 | 33 | 1 | 8.192 | N/A | N/A | N/A |
| BF16 | 16 | 256 | 128 | 0 | 6.880 | N/A | N/A | N/A |
| BF16 | 16 | 256 | 128 | 1 | 20.480 | N/A | N/A | N/A |
| BF16 | 3 | 2048 | 17 | 0 | 31.616 | N/A | N/A | N/A |
| BF16 | 3 | 2048 | 17 | 1 | 69.568 | N/A | N/A | N/A |
| BF16 | 1 | 4096 | 128 | 0 | 60.416 | N/A | N/A | N/A |
| BF16 | 1 | 4096 | 128 | 1 | 269.312 | N/A | N/A | N/A |
| BF16 | 1 | 7168 | 64 | 0 | 103.232 | N/A | N/A | N/A |
| BF16 | 1 | 7168 | 64 | 1 | 239.616 | N/A | N/A | N/A |
| BF16 | 1 | 16384 | 17 | 0 | 228.352 | N/A | N/A | N/A |
| BF16 | 1 | 16384 | 17 | 1 | 531.488 | N/A | N/A | N/A |
| BF16 | 1 | 128 | 4096 | 0 | 54.272 | N/A | N/A | N/A |
| BF16 | 1 | 128 | 4096 | 1 | 269.312 | N/A | N/A | N/A |
| FP16 | 1 | 7 | 1 | 0 | 4.128 | N/A | N/A | N/A |
| FP16 | 1 | 7 | 1 | 1 | 4.096 | N/A | N/A | N/A |
| FP16 | 3 | 129 | 33 | 0 | 5.120 | N/A | N/A | N/A |
| FP16 | 3 | 129 | 33 | 1 | 8.192 | N/A | N/A | N/A |
| FP16 | 16 | 256 | 128 | 0 | 7.072 | N/A | N/A | N/A |
| FP16 | 16 | 256 | 128 | 1 | 20.480 | N/A | N/A | N/A |
| FP16 | 3 | 2048 | 17 | 0 | 29.888 | N/A | N/A | N/A |
| FP16 | 3 | 2048 | 17 | 1 | 70.656 | N/A | N/A | N/A |
| FP16 | 1 | 4096 | 128 | 0 | 59.392 | N/A | N/A | N/A |
| FP16 | 1 | 4096 | 128 | 1 | 271.360 | N/A | N/A | N/A |
| FP16 | 1 | 7168 | 64 | 0 | 98.304 | N/A | N/A | N/A |
| FP16 | 1 | 7168 | 64 | 1 | 241.664 | N/A | N/A | N/A |
| FP16 | 1 | 16384 | 17 | 0 | 219.136 | N/A | N/A | N/A |
| FP16 | 1 | 16384 | 17 | 1 | 528.384 | N/A | N/A | N/A |
| FP16 | 1 | 128 | 4096 | 0 | 53.248 | N/A | N/A | N/A |
| FP16 | 1 | 128 | 4096 | 1 | 266.176 | N/A | N/A | N/A |

## 数据与复核

所有表格均从上述相对链接结果逐项计算。复核按每组完整配置键唯一匹配基线，验证共同配置集合一致、记录数完整、时间为正；汇总使用未舍入比率的对数均值。没有硬件实测的步骤不推算分数。源数据包含原始 samples_ms，可检查抖动；此报告不将样本离散性换算为统计置信度。

输入数据 SHA256（可追溯此报告所用快照）：

| 数据 | SHA256 |
| --- | --- |
| [all-timings.csv](../tests/AddRMSNorm/results/all-timings.csv) | 020d73ef9f1d1e3c9be1a80863fa6e4f8fbb2a313970381d3756197a433cafa1 |
| [fusion-validation.json](../tests/AddRMSNorm/results/fusion-validation.json) | 079b2a87154cfe881679559a428c00a8da93acdfe410a96109254099284a9ec8 |
| [gemm-timings.json](../tests/AddRMSNorm/results/gemm-timings.json) | 99ea3f079a874b27daca28184a8edd594bfc151c5b7e6fd5f585d552235f224c |
| [quant-timings.json](../tests/AddRMSNorm/results/quant-timings.json) | e1ff19464695aa9f050e00e02cc30bf2c49d1c1f9d3199cc77879771807d593f |
| [step4d_redundant_warps-timings.csv](../tests/AddRMSNorm/results/step4d_redundant_warps-timings.csv) | bd4767a4703a21c2e59e6822af6aafc2e7c5ca21a23f10419a3646ddf110fa64 |
| [step4e_vector_resident-timings.csv](../tests/AddRMSNorm/results/step4e_vector_resident-timings.csv) | 1959521eee3bbb477ebb69c57a43ef1ade77257d3981ad09bbed8f8d538fe551 |
