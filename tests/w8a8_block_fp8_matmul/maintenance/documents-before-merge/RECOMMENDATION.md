# 最终推荐与性能解释

基于RTX4090/SM89本项目的CUDA Graph内部event计时；完整样本在results/gemm-matched-timings.json、fusion-pipeline和decode文件。热缓存、固定输入，不等同整模型吞吐。所有阶段保留，包括回退的persistent/swizzle和SIMT decode候选。

| BF16、K1024 | 朴素BF16反量化+cuBLAS | per-tensorFP8 | per-token/channelFP8 | block128FP8 | persistent | L2 swizzle | async流水 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1,N128 | 0.007168 ms | 0.007168 | 0.008000 | 0.009280 | 0.010048 | 0.010240 | 0.008192 |
| M8,N576 | 0.012288 ms | 0.008192 | 0.008192 | 0.010368 | 0.010240 | 0.011008 | 0.008192 |
| M128,N1024 | 0.014336–0.015360 ms | 0.009312 | 0.009216 | 0.012512 | 0.012640 | 0.013408 | 0.011968 |
| M1024,N1024 | 0.030464–0.030720 ms | 0.057248 | 0.056320 | 0.060160 | 0.077568 | 0.082688 | 0.069472 |
| M4096,N1024 | 0.087040–0.089088 ms | 0.185248 | 0.184320 | 0.190368 | 0.301056 | 0.320768 | 0.267968 |

朴素一列给三个scale mode对应的范围，因为反量化语义不同。比较加速比应按同mode取基线，逐阶段ANALYSIS已附表。

当前SM89形状推荐：
- 接口输入若已经是block128量化且M<=128，优先实测step09_async_pipeline；例M8,N576比同模式基线约1.5x，M128,N1024约1.28x。M1,N128仍慢于基线，应保留选择而非静默换实现。
- per-token/channel与per-tensor是不同量化契约，不能为速度把block128降为tensor；满足契约时M8/N576的stage01/02约1.5x基线。
- 大prefill（当前M1024/4096,NK1024）由cuBLAS基线更快。本项目自写16x32 MMA tile粒度小、global operand装载冗余和标量scale提升占比高。persistent两CTA/SM限制并行度，swizzle不能补偿；step09改善step05但没胜过成熟cuBLAS。完整代码均保留，不将最后优化自动标成最优。
- step17用SIMT在warp中复用权重，M8,N576约0.02048ms，当前不推荐；它证实decode专用的字节复用并不自动胜过SM89矩阵核。M1,N128约0.008384ms也未胜出。
- 上游融合的量化/旋转和完整量化+GEMM分别有原始计时16条；选型应包含这一成本。量化/FP8输出/F4打包的独立开销已随验证保存。
- Hopper/Blackwell阶段没有本机性能推荐。所有数据仅为交叉编译证据及设计；目标硬件执行verify_arch.sh后方可比较。厂商1550TFLOPS等数据不作为本项目结果。

精度说明：FP8输出和原矩阵比较至少cos0.999；量化后点积与FP64参考同时记录max_abs、normL2及绝对乘积和归一化误差。接近0的元素可能relative error大，严格mismatch统计已保存；不能声称逐位等于BF16 cuBLAS。NVFP4信息损失更明显，其round-trip/nearest-code正确性和实际cos独立记录；不宣称达到FP8精度门槛。
