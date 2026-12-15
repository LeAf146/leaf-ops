# W8A8 block FP8 GEMM 测试与历史结果

算子实现、阶段内核、CUTLASS 参考和构建入口见 [算子总 README](../../w8a8_block_fp8_matmul/README.md#implementation)。本目录集中验证、benchmark、sanitizer、结果生成工具及原始历史结果；性能口径与逐配置评分见 [benchmark.md](../../w8a8_block_fp8_matmul/benchmark.md)。

`validation.py` 中 `ROOT` 指向 `w8a8_block_fp8_matmul`，`RESULTS` 指向本目录下 `results`。所有脚本从本目录通过相邻 `validation` 模块复用测试辅助函数，动态库始终从算子目录加载。

## 复现入口

以下命令按仓库原 Linux/CUDA 环境编写；本次目录整理没有重跑 GPU 测试。

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build_sm89.sh
bash build_arch.sh
bash build_four_tma.sh
bash build_nvfp4_native.sh
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_quant.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_nvfp4.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fusions.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fused_rotation.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fp8_output.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_decode.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/benchmark_matched.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/benchmark.py --stage step17_decode_weight_reuse
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_epilogue.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/sanitizer_driver.py
python ../tests/w8a8_block_fp8_matmul/document_results.py
bash verify_arch.sh
```

`document_results.py` 更新逐阶段 `ANALYSIS.md` 与测试结果索引；不会覆盖算子 README 或独立 benchmark。SM90/SM100 的 verify 只有在对应 GPU 上才执行，4090 上会明确标为未执行。

## 文件

- [results](results/)：验证、benchmark、编译与 sanitizer 历史数据。
- [maintenance](maintenance/)：迁移哈希记录与迁移前同步清单快照。
- [合并前文档归档](maintenance/documents-before-merge/README.md)：原 COVERAGE、IMPLEMENTATION、STATUS、RECOMMENDATION；仅历史记录，正式内容已合并至算子 README。
