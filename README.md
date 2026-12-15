# CUDA 算子从朴素到优化：项目总览

本仓库包含五个 CUDA 算子、共 **77 个优化阶段**，围绕单卡上的融合、访存、规约、量化与架构专用指令逐步优化。每个阶段保留源码、瓶颈分析及构建与运行命令；数值契约与阶段覆盖集中在各算子的 README，逐配置性能报告独立保留为 benchmark.md；验证代码和原始性能样本统一集中在根目录 tests 下对应的算子目录。

## 算子对比与教程

| 算子与教程 | 主要工作 | 优化关注点 |
|---|---|---|
| [AddRMSNorm](<AddRMSNorm/README.md>) | 残差更新与 RMSNorm | 访存、行内规约与启动开销；量化及相邻 GEMM 融合 |
| [SiluAndMul](<SiluAndMul/README.md>) | 门控激活与逐元素乘法 | 向量化、对齐与舍入语义；投影、MoE 及输出量化融合 |
| [QKNormRoPE](<QKNormRoPE/README.md>) | 每个 head 的 Q/K 归一化与 RoPE | 小行规约与启动开销；packed QKV 布局、KV cache 写入及上下游融合 |
| [FlashAttention](<FlashAttention/README.md>) | Attention 前向与反向 | 避免物化中间矩阵；矩阵计算、数据搬运与 softmax 的流水重叠 |
| [w8a8_block_fp8_matmul](<w8a8_block_fp8_matmul/README.md>) | FP8 输入的矩阵乘与量化链路 | 大批量下的矩阵计算与流水，小批量下的权重读取；scale 粒度、布局及分段累加 |

具体瓶颈和实现选择随形状、精度及 GPU 架构变化，详细结论通过下表查阅。

## 实现与验证入口

| 算子 | 接口、数值契约与复现 | 优化项与阶段对应 | 验证状态 | 原始结果 |
|---|---|---|---|---|
| AddRMSNorm | [实现说明](<AddRMSNorm/README.md#implementation>) | [覆盖清单](<AddRMSNorm/README.md#coverage>) | [状态记录](<AddRMSNorm/README.md#status>) | [结果目录](<tests/AddRMSNorm/results/>) |
| SiluAndMul | [实现说明](<SiluAndMul/README.md#implementation>) | [覆盖清单](<SiluAndMul/README.md#coverage>) | [状态记录](<SiluAndMul/README.md#status>) | [结果目录](<tests/SiluAndMul/results/>) |
| QKNormRoPE | [实现说明](<QKNormRoPE/README.md#implementation>) | [覆盖清单](<QKNormRoPE/README.md#coverage>) | [状态记录](<QKNormRoPE/README.md#status>) | [结果目录](<tests/QKNormRoPE/results/>) |
| FlashAttention | [实现说明](<FlashAttention/README.md#implementation>) | [覆盖清单](<FlashAttention/README.md#coverage>) | [状态记录](<FlashAttention/README.md#status>) | [结果目录](<tests/FlashAttention/results/>) |
| w8a8_block_fp8_matmul | [实现说明](<w8a8_block_fp8_matmul/README.md#implementation>) | [覆盖清单](<w8a8_block_fp8_matmul/README.md#coverage>) | [状态记录](<w8a8_block_fp8_matmul/README.md#status>) | [结果目录](<tests/w8a8_block_fp8_matmul/results/>) |

测试入口：[AddRMSNorm](<tests/AddRMSNorm/README.md>) · [SiluAndMul](<tests/SiluAndMul/README.md>) · [QKNormRoPE](<tests/QKNormRoPE/README.md>) · [FlashAttention](<tests/FlashAttention/README.md>) · [FP8 GEMM](<tests/w8a8_block_fp8_matmul/README.md>)。算子源码和构建入口保留在各自算子目录。

逐阶段性能报告：[AddRMSNorm](<AddRMSNorm/benchmark.md>) · [SiluAndMul](<SiluAndMul/benchmark.md>) · [QKNormRoPE](<QKNormRoPE/benchmark.md>) · [FlashAttention](<FlashAttention/benchmark.md>) · [FP8 GEMM](<w8a8_block_fp8_matmul/benchmark.md>)。

FP8 GEMM 的形状选择与基线取舍另见[实测推荐](<w8a8_block_fp8_matmul/README.md#recommendation>)。

建议按以下顺序阅读：

1. 读教程，理解从朴素实现到融合、流水和架构优化的路线。
2. 读实现说明，确认接口、布局、舍入语义、边界条件及构建与验证命令。
3. 从覆盖清单定位优化阶段，再查该阶段的分析文档、源码和结果。
4. 结合状态记录和原始结果，判断正确性、性能及适用范围。

各算子的教程保留原始调研，后续发现的错误与实现差异记录在实现说明、覆盖清单和阶段分析中。涉及本项目的具体结论，以这些后续说明及对应验证证据为准。公共代码位于各算子的共享目录，架构参考源码和 NVIDIA 许可证位于第三方源码目录。

## 历史验证与交付记录（2026-12-15）

下表汇总开发与交付时的记录，具体范围见各算子的状态记录；源码修改后需要重新验证，历史结果不会自动更新。

| 算子 | 阶段 | 历史验证摘要 | 历史同步文件数 |
|---|---:|---|---:|
| AddRMSNorm | 12 | 普通阶段 432 组、量化 36 组、GEMM 32 组及原生 sanitizer 通过；TMA 仅 SM90a 编译 | 98 |
| SiluAndMul | 14 | 普通/变体 980 组、量化 192 组、投影 24 组、量化 GEMM 8 组及四项 sanitizer 通过；256 位访问阶段仅 SM100a 编译 | 114 |
| QKNormRoPE | 11 | 普通 1008 组、模型 cache 54 组、grid 112 组、融合 22 组及四项 sanitizer 通过；PDL 仅 SM90a 编译 | 109 |
| FlashAttention | 21 | 基础、Tensor Core、寄存器 P、FP8 配方和反向有实机记录，安全检查零错误；Hopper/Blackwell 专属路径仅编译 | 288 |
| w8a8_block_fp8_matmul | 19 | 量化、矩阵、融合、FP8 输出和 decode 有实机记录，四项 sanitizer 通过；SM90/SM100 专属路径仅编译 | 211 |

五个算子共 77 个阶段，完成后曾逐一从 AutoDL 同步到本地。历史交付核验对 **820 个清单文件**重新计算 SHA256，并检查各阶段的源码和分析文档，记录为 `PASS`。该记录说明当时的文件完整性与同步一致性；当前工作树修改后的哈希或 GPU 正确性需要另行验证。

同步工具、同步清单和本地传输回执属于本地维护记录，不属于发布源码仓库。

## 开发环境与复现

算子在 AutoDL Linux 主机的 NVIDIA RTX 4090（SM89）上开发和运行。验证主机记录的主要环境为 CUDA Toolkit 12.8、GCC 11.4、Python 3.12.3 和 PyTorch 2.8.0+cu128；专用架构交叉编译另使用 CUDA 12.9.86 和 CUTLASS 4.2.0。

大部分 SM89 阶段需要 CUDA、cuBLAS 和 PyTorch；SM90/SM100 阶段还需要 CUDA 12.9 和 CUTLASS 示例或头文件。具体依赖、构建命令及目标 GPU 见各算子的实现说明和阶段分析，原开发主机的环境入口如下：

```bash
cd /root/cuda_ops
source /root/cuda_ops/env.sh
python -m pip check
```

在已配置 CUDA/CUTLASS 的 Linux 主机上，按对应算子的实现说明逐阶段构建、验证。**所有 GPU 测试与计时串行运行**，使用：

```bash
flock -x /tmp/cuda_ops_gpu.lock <验证或计时命令>
```

完整历史环境检查保留为本地记录，本地机器绝对路径与安装包不作为源码仓库依赖。

## 验证方法与限制

- **数值与安全**：验证包括 FP16/BF16、显式数值契约、边界、布局、必要的原地别名、重复运行及 Compute Sanitizer 四项检查。普通阶段、融合、模型变体和量化使用各自明确的参考；舍入语义单独说明，未声称全部逐位一致。
- **性能**：采用 CUDA Graph 内事件计时，保留原始误差、计时样本和运行日志。负收益结果也保留，最后一个阶段需要按实际形状和测量结果判断是否适用。
- **架构专用路径**：TMA/WGMMA/PDL、SM100 的 TMEM/tcgen05、原生 block scale、2-CTA/2-SM MMA、UTCCP 和 256 位访问有实现及交叉编译记录。RTX 4090 不能执行对应硬件功能；目标 GPU 的运行正确性与性能仍需按各阶段命令验证。
- **硬件计数器**：Nsight Compute 受到宿主机权限 `ERR_NVGPUCTRPERM` 限制，无法取得真实 DRAM、SM 或 Tensor 利用率。使用可用的 CUDA Event 与 Nsight Systems 时间线，不把理论流量或模型推算当成硬件计数器。
- **范围**：仅 AddRMSNorm 的 TP all-reduce 融合因需要多 GPU 而排除，见[覆盖清单](<AddRMSNorm/README.md#coverage>)；单卡 CTA 集群和 2-SM MMA 保留实现。

## 实测取舍示例

以下数字来自已有记录，完整形状、误差、计时条件和适用范围见对应文档及原始结果。

- **FlashAttention**：完整 8192×8192、D128、单头 causal、BF16 的中位数为：朴素 19.567 ms，成熟 CUTLASS Tensor Core 0.599 ms，自写寄存器 P 双缓冲 1.192 ms。在线算法、共享布局和软件 exp 等比较阶段完整保留；软件 exp 密集设备采样最大相对误差为 7.4879e-5。FP8 路径采用 Q/K 双侧一致 Hadamard，纠正只旋转 Q 不能保持 QK 内积的问题。详见[实测与调研纠正](<FlashAttention/README.md#implementation>)。
- **FP8 GEMM**：M=8、N=576、K=1024、BF16 输出、输入已量化时，原生 tensor/token-channel 和异步 block 流水约 0.008192 ms，同量化模式的反量化 cuBLAS 基线约 0.012288 ms；M=4096、N=K=1024 时自写 tile 方案慢于 cuBLAS，保留基线选择。`per-tensor`、`token/channel` 与 `block128` 的精度契约不同，不能为速度相互替换。详见[实测推荐](<w8a8_block_fp8_matmul/README.md#recommendation>)。

## 补充调研来源

主要参考文献随各算子教程维护。以下保留原跨算子调研（2026-12-14）中额外收录的出处，链接所指版本的功能与性能应结合原文确认。

- 跨算子融合：[vLLM 融合 pass 文档](https://docs.vllm.ai/en/stable/design/fusions/)。
- QKNormRoPE：[vLLM PR #55926](https://github.com/vllm-project/vllm/pull/55926)；[vLLM Qwen3Next v0.34.0 文档](https://docs.vllm.ai/en/v0.34.0/api/vllm/model_executor/models/qwen3_next/)。
- FP8 GEMM：[Blackwell GPU Wiki 的 DeepGEMM 页面](https://0xsero.github.io/blackwell-gpu-wiki/kernels/deepgemm/)；[DeepGEMM SM100 kernel 文档](https://deepwiki.com/deepseek-ai/DeepGEMM/4.2-sm100-kernel-implementations)；[DeepGEMM 源码走读](https://github.com/qfc-network/ai-infra/blob/main/deepseek/open-source-week/deep-gemm/en.md)。
- SM120 相关实现：[FlashInfer PR #6504](https://github.com/flashinfer-ai/flashinfer/pull/6504)。

## 许可

各第三方源码目录保留上游许可文件与版权声明。当前仓库未指定统一的项目级许可证；公开发布前请确认自有源码的授权，并检查各第三方文件的许可条件。
