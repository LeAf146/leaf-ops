# SiluAndMul 测试与历史结果

算子接口、构建、覆盖与历史状态见 [SiluAndMul README](../../SiluAndMul/README.md)，完整评分见 [benchmark](../../SiluAndMul/benchmark.md)。本目录集中测试代码与历史记录，本次整理未补测 GPU。

## 目录与路径

- `validation.py`、`validate_*.py`：输入、FP64 参考、契约、量化、投影与 SM100 验证。
- `benchmark_advanced.py`、`benchmark_split.py`：编译器、融合链与行拆分计时。
- `sanitizer_driver.cu`、`sanitizer_gemm.cu`：独立纯 CUDA 检查驱动。
- [results](results/)：原始结果、构建和 Sanitizer 日志、历史可执行文件，原字节保留。
- [maintenance](maintenance/)：迁移映射、原同步清单、旧文档及 Python 缓存归档；历史清单描述迁移前快照。

Python `ROOT` 指向仓库算子目录，`RESULTS` 指向本目录的 results；实现动态库由前者加载，所有测试输出写入后者。生产 dispatch 不导入 validation，也不读取 results；其 opt-in split 表已提取到算子配置。

## 复现

原开发 Linux 配置中的环境脚本与 CUDA 路径需按本机调整，在仓库根目录运行：

```bash
cd /root/cuda_ops
source /root/cuda_ops/env.sh
bash SiluAndMul/build.sh all
flock -x /tmp/cuda_ops_gpu.lock python tests/SiluAndMul/validation.py --bench
flock -x /tmp/cuda_ops_gpu.lock python tests/SiluAndMul/validation.py --stage step06_model_variants --bench
flock -x /tmp/cuda_ops_gpu.lock python tests/SiluAndMul/validate_quant.py
flock -x /tmp/cuda_ops_gpu.lock python tests/SiluAndMul/validate_gemm.py
flock -x /tmp/cuda_ops_gpu.lock python tests/SiluAndMul/validate_quant_gemm.py
flock -x /tmp/cuda_ops_gpu.lock python tests/SiluAndMul/validate_contracts.py
flock -x /tmp/cuda_ops_gpu.lock python tests/SiluAndMul/validate_extra.py
flock -x /tmp/cuda_ops_gpu.lock python tests/SiluAndMul/benchmark_split.py
MAX_JOBS=1 TORCHINDUCTOR_COMPILE_THREADS=1 flock -x /tmp/cuda_ops_gpu.lock python tests/SiluAndMul/benchmark_advanced.py
python tests/SiluAndMul/document_results.py
# 仅 SM100：
flock -x /tmp/cuda_ops_gpu.lock python tests/SiluAndMul/validate_sm100.py
```

`document_results.py` 仅更新已有阶段分析的计时段，保留分析正文和复现命令，不重建旧 COVERAGE/IMPLEMENTATION/STATUS，不覆盖 README 或 benchmark。

## Compute Sanitizer

```bash
cd /root/cuda_ops
nvcc -std=c++17 -O3 -lineinfo -arch=sm_89 tests/SiluAndMul/sanitizer_driver.cu -ldl -o tests/SiluAndMul/results/sanitizer_driver
nvcc -std=c++17 -O3 -lineinfo -arch=sm_89 tests/SiluAndMul/sanitizer_gemm.cu -ldl -o tests/SiluAndMul/results/sanitizer_gemm
ordinary=(SiluAndMul/step00*/libsilu.so SiluAndMul/step01*/libsilu.so SiluAndMul/step02*/libsilu.so SiluAndMul/step03*/libsilu.so SiluAndMul/step05*/libsilu.so SiluAndMul/step06*/libsilu.so SiluAndMul/step07*/libsilu.so SiluAndMul/step08*/libsilu.so)
fusions=(SiluAndMul/step09*/libsilu.so SiluAndMul/step10*/libsilu.so SiluAndMul/step11*/libsilu.so SiluAndMul/step12*/libsilu.so)
for tool in memcheck racecheck synccheck initcheck; do
  flock -x /tmp/cuda_ops_gpu.lock compute-sanitizer --tool "$tool" --error-exitcode 1 tests/SiluAndMul/results/sanitizer_driver "${ordinary[@]}" > "tests/SiluAndMul/results/native-sanitizer-${tool}.log" 2>&1
  flock -x /tmp/cuda_ops_gpu.lock compute-sanitizer --tool "$tool" --error-exitcode 1 tests/SiluAndMul/results/sanitizer_gemm "${fusions[@]}" > "tests/SiluAndMul/results/fusion-sanitizer-${tool}.log" 2>&1
done
```
