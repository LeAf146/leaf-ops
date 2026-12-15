# 从固定版本 CUTLASS 示例复制生成原生 NVFP4-BF16 GEMM 阶段运行程序源码。
from pathlib import Path
root=Path(__file__).resolve().parent
src=root/'vendor/cutlass-examples/72_blackwell_narrow_precision_gemm/72a_blackwell_nvfp4_bf16_gemm.cu'
stage=root/'step14_nvfp4_twolevel_native';stage.mkdir(exist_ok=True)
(stage/'runner.cu').write_text(src.read_text())
print('NVFP4_BF16_NATIVE_RUNNER_GENERATED')
