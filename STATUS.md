# CUDA 算子开发状态

目标：完整落实远程五个算子文档中的所有单卡优化；专用硬件实现需要交叉编译，可注明未在 RTX 4090 运行。每算子完成即同步本地并核验 SHA256。

## 协作及验证约定

- 本仓库是在 AutoDL Linux 主机上开发，并同步到当前 Git 工作树。
- GPU：RTX 4090 / SM89；默认 CUDA12.8，另有12.9编译器。环境入口 `/root/cuda_ops/env.sh`。
- 所有GPU验证与计时使用 `flock -x /tmp/cuda_ops_gpu.lock` 串行执行。
- Nsight Compute 硬件计数器因 `ERR_NVGPUCTRPERM` 不可用，禁止将模型推算流量当作实测计数器。
- 各算子保持原始教程 README；新增逐阶段分析、COVERAGE、STATUS和结果记录。
- 用户明确要求不再调用子代理；由主agent串行实现各算子。原子任务已中止，遗留代码需主agent检查验证后方能计入成果。

## 当前进度（2026-12-15）

| 算子 | 当前状态 | 待完成 |
|---|---|---|
| AddRMSNorm | 12阶段完成，普通阶段432组、量化36组、GEMM32组及原生sanitizer通过，TMA仅SM90a编译 | 已远程->本地同步98文件，SHA256全部一致 |
| SiluAndMul | 14阶段完成，普通/变体980组、量化192组、投影24组、量化GEMM8组，四项sanitizer均通过 | 已远程->本地同步114文件，SHA256全部一致 |
| QKNormRoPE | 11阶段完成，普通1008组、模型cache54组、grid112组、融合22组及四项sanitizer通过，PDL仅SM90a编译 | 已远程->本地同步109文件，SHA256全部一致 |
| FlashAttention | 21阶段完成，基础/Tensor/寄存器P/FP8/反向均实机，Hopper/Blackwell仅编译；安全检查零错误 | 已远程->本地同步288文件，SHA256全部一致 |
| w8a8_block_fp8_matmul | 19阶段完成，量化/矩阵/融合/FP8输出/decode实机；SM90/100仅编译；四项sanitizer通过 | 已远程->本地同步211文件，SHA256全部一致 |

五个算子已完成并逐一同步。最终DELIVERY_AUDIT再次计算820个清单文件SHA256、核对77阶段源码和ANALYSIS，全部PASS。专用硬件阶段仅编译成功不能标记为运行验证，其限制和目标硬件命令完整保留。
