# CUDA 算子从朴素到优化：完整交付

本仓库包含五个 CUDA 算子共 **77 个阶段**。开发时已将各算子结果与远端逐文件核对 SHA256；同步清单和传输回执仅作本地维护记录，不属于此源码仓库。

## 成果导航

| 算子 | 阶段 | 同步清单 | 覆盖与复现 |
|---|---:|---:|---|
| AddRMSNorm | 12 | 98 | [优化覆盖](AddRMSNorm/COVERAGE.md) · [实现与复现](AddRMSNorm/IMPLEMENTATION.md) |
| SiluAndMul | 14 | 114 | [优化覆盖](SiluAndMul/COVERAGE.md) · [实现与复现](SiluAndMul/IMPLEMENTATION.md) |
| QKNormRoPE | 11 | 109 | [优化覆盖](QKNormRoPE/COVERAGE.md) · [实现与复现](QKNormRoPE/IMPLEMENTATION.md) |
| FlashAttention | 21 | 288 | [优化覆盖](FlashAttention/COVERAGE.md) · [实现与复现](FlashAttention/IMPLEMENTATION.md) |
| w8a8_block_fp8_matmul | 19 | 211 | [优化覆盖](w8a8_block_fp8_matmul/COVERAGE.md) · [实现与复现](w8a8_block_fp8_matmul/IMPLEMENTATION.md) · [实测推荐](w8a8_block_fp8_matmul/RECOMMENDATION.md) |

每个按序step目录包含源码/入口、ANALYSIS中的瓶颈、修改、原理、限制、构建与运行命令。公共内核位于对应算子的common，架构参考源码及NVIDIA许可证位于vendor；全部结果保存在对应results目录。原始教程README保留，发现的语义/数学错误在实现文档更正。没有把仅优化说明或泛用框架回退当作专用指令实现。

## 验证与限制

开发和实机环境见 [环境说明](ENVIRONMENT.md)。

- 实机验证包括FP16/BF16、显式数值契约、边界、布局、必要原地别名、重复运行、CUDA Graph内部事件计时、Compute Sanitizer四项检查。不同融合的舍入语义单独说明，未声称全部bitexact。
- 每阶段保存原始误差、计时样本和运行日志。普通阶段、融合、模型变体和量化使用各自明确参考。错误与负收益保留分析；最后阶段不自动视为最优。
- TMA/WGMMA/PDL、SM100的TMEM/tcgen05/原生block scale/2CTA/UTCCP/256bit访问已真实实现并交叉编译。RTX4090不能执行对应硬件功能；**只标“已实现、已编译”，不标目标GPU运行正确或性能达标**。阶段文档和verify_arch提供Hopper/Blackwell运行命令。
- 单卡CTA集群、2SM MMA没有因多卡理由排除。仅AddRMSNorm TP all-reduce一项明确需要多GPU，按授权范围排除，见覆盖清单。
- NCU硬件计数器被宿主机权限限制为ERR_NVGPUCTRPERM；不能取得真实DRAM/SM/Tensor利用率。采用可用Event计时与Nsight Systems，理论流量不冒充DRAM计数器。

## 已保留的实测取舍

FlashAttention完整8192×8192、D128、单头causal，BF16：朴素19.567ms，成熟CUTLASS Tensor Core0.599ms，自写寄存器P双缓冲1.192ms。在线算法/共享布局/软件exp等比较阶段完整保留。软件exp密集设备采样最大相对误差7.4879e-5；FP8一致双侧Hadamard修正了只转Q不能保持QK的问题。

FP8 GEMM在M8,N576,K1024的BF16已量化输入上，原生tensor/token-channel和异步block流水约0.008192ms，同量化模式反量化cuBLAS基线0.012288ms。M4096,NK1024时该自写tile方案慢于cuBLAS；推荐如实保留基线选择，持久化/swizzle和decode候选的回退未删除。精度契约不同的per-tensor、token/channel与block128不能为速度相互偷偷替换。

## 复现入口

按各算子 IMPLEMENTATION 和阶段 ANALYSIS 中的命令，在已配置 CUDA/CUTLASS 的 Linux 主机上逐阶段构建、验证。所有 GPU 测试和计时应串行运行，并使用：

```bash
flock -x /tmp/cuda_ops_gpu.lock <验证或计时命令>
```

各阶段的配置、参考数据和原始结构化计时结果随源码保留。同步工具、同步清单和本地传输回执不属于发布仓库。

## 许可

各 vendor 子目录保留其上游许可文件与版权声明。当前仓库未指定统一的项目级许可证；公开发布前请确认自有源码的授权，并检查各 vendor 文件的许可条件。
