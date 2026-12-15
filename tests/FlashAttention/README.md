# FlashAttention 测试与历史结果

实现和构建见 [算子 README](../../FlashAttention/README.md)，评分见独立 [benchmark](../../FlashAttention/benchmark.md)。本目录集中 validation、validate/benchmark、Sanitizer、软件 exp 拟合、架构验证和原始结果。ROOT 为实现目录，RESULTS 为本目录 results。

## 运行

在已配置 CUDA/PyTorch 的 Linux 主机执行；路径和 env.sh 为原开发环境，按实际安装调整。

```bash
cd /root/cuda_ops
source /root/cuda_ops/env.sh
bash FlashAttention/build.sh all
python tests/FlashAttention/validation.py --bench
python tests/FlashAttention/validate_tensor.py
python tests/FlashAttention/validate_register_p.py
python tests/FlashAttention/validate_register_p.py --stage step4d_register_p_async
python tests/FlashAttention/validate_edges.py
python tests/FlashAttention/validate_full8192.py
python tests/FlashAttention/validate_fp8_recipe.py
python tests/FlashAttention/benchmark_fp8_transform.py
python tests/FlashAttention/validate_partial_exp.py
python tests/FlashAttention/benchmark_splitk.py
python tests/FlashAttention/validate_backward.py
python tests/FlashAttention/validate_scheduler.py
# 需 numpy/scipy，仅拟合分析，不生成内核：
python tests/FlashAttention/fit_exp2.py
# Hopper/Blackwell：先按算子 README 交叉构建对应 runner，再执行：
bash tests/FlashAttention/verify_arch.sh
# 仅更新阶段分析的计时小节，不生成旧总览文档或覆盖 README：
python tests/FlashAttention/document_results.py
```

GPU 测试/计时应串行并使用 `flock -x /tmp/cuda_ops_gpu.lock <命令>`。嵌套 step7d 的历史重复验证入口保留在本目录对应子目录，执行时自动定位公共测试模块。

## Sanitizer

```bash
cd /root/cuda_ops
nvcc -std=c++17 -O3 -lineinfo -arch=sm_89 tests/FlashAttention/sanitizer_driver.cu -ldl -o tests/FlashAttention/results/sanitizer_driver
for tool in memcheck racecheck synccheck initcheck; do
  flock -x /tmp/cuda_ops_gpu.lock compute-sanitizer --tool "$tool" --error-exitcode 1 tests/FlashAttention/results/sanitizer_driver "$PWD"/FlashAttention/step[0-3]*/operator.so "$PWD"/FlashAttention/step4_nonmatmul/operator.so > "tests/FlashAttention/results/native-sanitizer-${tool}.log" 2>&1
done
# 其他独立分支用例（在相同 compute-sanitizer 前缀后执行）：
python tests/FlashAttention/validate_branch_safety.py
python tests/FlashAttention/validate_advanced_safety.py
```

[results](results/) 原样保留历史数据、日志和可执行文件；顶层旧失败日志位于其 build-errors。原 SYNC_MANIFEST 和迁移映射位于 [maintenance](maintenance/)，描述迁移前快照。旧文档在 [归档](maintenance/documents-before-merge/README.md)，过期 Python 缓存仅作迁移前原件保存。未重跑 GPU、未刷新历史结果。
