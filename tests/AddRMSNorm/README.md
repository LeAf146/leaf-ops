# AddRMSNorm 测试与历史结果

算子实现、动态库、分派入口及构建保留于 [AddRMSNorm](../../AddRMSNorm/README.md#implementation)。本目录集中正确性验证、benchmark、Compute Sanitizer 驱动、结果生成工具与原始结果；逐阶段评分见 [benchmark](../../AddRMSNorm/benchmark.md)。本次目录迁移没有重新运行 GPU 测试，结果仍是历史 RTX 4090 / SM89 记录。

## 目录

- `validation.py`、`validate_*.py`：正确性、布局、契约和 TMA 验证。
- `benchmark_fusions.py`、`benchmark_gemm.py`：融合与分离链计时。
- `sanitizer_driver.cu`：独立纯 CUDA 安全检查驱动。
- [results](results/)：所有历史计时、日志、编译日志及已有 sanitizer 可执行文件；保留原字节内容。
- [legacy](legacy/)：早期 BF16 standalone 测试程序、可执行文件及公共测例 harness；不属于新版算子接口。
- [maintenance](maintenance/)：历史同步清单及本次迁移映射。原 `SYNC_MANIFEST.json` 保持原样，其路径和哈希描述迁移前历史快照，不代表当前目录校验结果。

脚本中的 `ROOT` 指向仓库的 `AddRMSNorm` 算子目录，`RESULTS` 指向本目录的 `results`；动态库从前者加载，测试输出只写后者。`validation.py` 从算子侧 [runtime.py](../../AddRMSNorm/runtime.py) 复用调用签名，算子分派不依赖本目录。

## 复现

以下在仓库根目录运行，Linux 主机需要已配置 CUDA、PyTorch；环境脚本为原开发主机入口，可按本机安装调整。

```bash
cd /root/cuda_ops
source /root/cuda_ops/env.sh
bash AddRMSNorm/build_stages.sh all
flock -x /tmp/cuda_ops_gpu.lock python tests/AddRMSNorm/validation.py --bench --full
flock -x /tmp/cuda_ops_gpu.lock python tests/AddRMSNorm/validate_contracts.py
flock -x /tmp/cuda_ops_gpu.lock python tests/AddRMSNorm/validate_fusions.py
flock -x /tmp/cuda_ops_gpu.lock python tests/AddRMSNorm/benchmark_fusions.py
flock -x /tmp/cuda_ops_gpu.lock python tests/AddRMSNorm/benchmark_gemm.py
python tests/AddRMSNorm/document_results.py
# 仅 Hopper：
flock -x /tmp/cuda_ops_gpu.lock python tests/AddRMSNorm/validate_tma.py
```

`document_results.py` 只刷新已有阶段分析里的 BF16/H4096 计时段，保留正文、复现命令及其他章节；不会重写逐阶段 benchmark 报告。

## Compute Sanitizer

```bash
cd /root/cuda_ops
nvcc -std=c++17 -O3 -lineinfo -arch=sm_89 tests/AddRMSNorm/sanitizer_driver.cu -ldl -o tests/AddRMSNorm/results/sanitizer_driver
for tool in memcheck racecheck synccheck initcheck; do
  flock -x /tmp/cuda_ops_gpu.lock compute-sanitizer --tool "$tool" --error-exitcode 1 tests/AddRMSNorm/results/sanitizer_driver "$PWD"/AddRMSNorm/step[0-4]*/librms.so > "tests/AddRMSNorm/results/native-sanitizer-${tool}.log" 2>&1
done
```

## 历史 standalone 入口

[build.sh](build.sh) 与 [run.sh](run.sh) 仅构建、运行 `legacy/step0_naive_3kernel`，产物留在 legacy，构建日志写入 `results/build/legacy_*.log`。新版阶段动态库使用算子目录的 `build_stages.sh`。

```bash
cd /root/cuda_ops/tests/AddRMSNorm
bash run.sh step0_naive_3kernel --M 1024,8192 --H 4096
```
