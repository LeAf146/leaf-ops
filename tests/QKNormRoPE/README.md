# QKNormRoPE 测试与历史结果

算子实现与构建见 [QKNormRoPE README](../../QKNormRoPE/README.md)，逐阶段评分见 [benchmark](../../QKNormRoPE/benchmark.md)。本目录集中 validation/validate、benchmark、debug、Sanitizer 与历史 results；本次迁移不补测。`ROOT` 指向算子目录，`RESULTS` 指向本目录的 results。生产 ABI 由 [runtime.py](../../QKNormRoPE/runtime.py) 提供。

## 运行

在已配置 CUDA/PyTorch 的 Linux 主机，从仓库根运行；环境脚本属于原开发主机，按本机调整。

```bash
cd /root/cuda_ops
source /root/cuda_ops/env.sh
bash QKNormRoPE/build.sh all
flock -x /tmp/cuda_ops_gpu.lock python tests/QKNormRoPE/validation.py --bench
flock -x /tmp/cuda_ops_gpu.lock python tests/QKNormRoPE/validate_variants.py
flock -x /tmp/cuda_ops_gpu.lock python tests/QKNormRoPE/validate_inplace.py
flock -x /tmp/cuda_ops_gpu.lock python tests/QKNormRoPE/validate_cache_edges.py
flock -x /tmp/cuda_ops_gpu.lock python tests/QKNormRoPE/benchmark_grid.py
flock -x /tmp/cuda_ops_gpu.lock python tests/QKNormRoPE/benchmark_timings.py
flock -x /tmp/cuda_ops_gpu.lock python tests/QKNormRoPE/validate_fusions.py
MAX_JOBS=1 TORCHINDUCTOR_COMPILE_THREADS=1 flock -x /tmp/cuda_ops_gpu.lock python tests/QKNormRoPE/benchmark_compile.py
# 仅 Hopper：
flock -x /tmp/cuda_ops_gpu.lock python tests/QKNormRoPE/validate_pdl.py
python tests/QKNormRoPE/document_results.py
```

`document_results.py` 仅更新已有 ANALYSIS 中的 BF16 计时表，不重新生成整合 README、覆盖/状态文档或 benchmark。`debug_attention.py` 只作独立诊断。

## Compute Sanitizer

```bash
cd /root/cuda_ops
nvcc -std=c++17 -O3 -arch=sm_89 tests/QKNormRoPE/sanitizer_driver.cu -ldl -o tests/QKNormRoPE/results/sanitizer_driver
nvcc -std=c++17 -O3 -arch=sm_89 tests/QKNormRoPE/sanitizer_fusions.cu -ldl -o tests/QKNormRoPE/results/sanitizer_fusions
for tool in memcheck racecheck synccheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 1 tests/QKNormRoPE/results/sanitizer_driver "$PWD"/QKNormRoPE/step[0-5]*/operator.so "$PWD"/QKNormRoPE/step7_variants/operator.so > "tests/QKNormRoPE/results/sanitizer-${tool}.log" 2>&1
  compute-sanitizer --tool "$tool" --error-exitcode 1 tests/QKNormRoPE/results/sanitizer_fusions "$PWD"/QKNormRoPE/step[89]*/operator.so > "tests/QKNormRoPE/results/fusion-sanitizer-${tool}.log" 2>&1
done
```

[results](results/) 保留历史字节数据。[maintenance](maintenance/) 保存迁移映射、旧同步清单、Python 缓存和合并前文档；历史清单不表示当前目录校验结果。
