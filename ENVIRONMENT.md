# 开发环境说明

算子在 AutoDL NVIDIA RTX 4090（SM89）上开发和运行。验证主机记录的环境为 CUDA Toolkit 12.8、GCC 11.4、Python 3.12.3、PyTorch 2.8.0+cu128；专用架构交叉编译另使用 CUDA 12.9.86 和 CUTLASS 4.2.0。完整历史环境记录见开发时留存的环境检查报告，不把本地机器绝对路径或安装包作为源码仓库依赖。

大部分 SM89 阶段需要 CUDA、cuBLAS 和 PyTorch；SM90/SM100 阶段还需要 CUDA 12.9 和 CUTLASS 示例/头文件。各算子的 IMPLEMENTATION 和逐阶段 ANALYSIS 列出具体依赖、构建命令和目标 GPU。交叉编译成功仅说明编译器接受目标代码，不能代替 Hopper/Blackwell 实机验证。

在 AutoDL 原开发环境中运行：

```bash
cd /root/cuda_ops
source /root/cuda_ops/env.sh
python -m pip check
```

所有 GPU 测试和计时使用：

```bash
flock -x /tmp/cuda_ops_gpu.lock <验证或计时命令>
```

Nsight Compute 硬件计数器在该主机受 `ERR_NVGPUCTRPERM` 限制。使用结果里的 CUDA Event 与 Nsight Systems 时间线；不将推算流量当作硬件计数器。
