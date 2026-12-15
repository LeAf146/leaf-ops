# 从固定版本 CUTLASS 示例生成 Hopper 与 Blackwell 专用 GEMM 阶段的运行程序源码。
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sources={
'step10_hopper_tma_wgmma':('67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling','67_hopper_fp8_warp_specialized_gemm_with_groupwise_scaling.cu'),
'step11_blackwell_groupwise':('81_blackwell_gemm_blockwise','81_blackwell_gemm_groupwise.cu'),
'step12_blackwell_mxfp8':('72_blackwell_narrow_precision_gemm','72c_blackwell_mixed_mxfp8_bf16_gemm.cu'),
'step13_blackwell_nvfp4':('72_blackwell_narrow_precision_gemm','72b_blackwell_nvfp4_nvfp4_gemm.cu'),
}
for stage,(directory,name) in sources.items():
    text=(ROOT/'vendor/cutlass-examples'/directory/name).read_text()
    # Local wrappers keep every upstream copyright line intact.
    if stage=='step12_blackwell_mxfp8':
        text=text.replace('cutlass::mx_float4_t<cutlass::float_e2m1_t>','cutlass::mx_float8_t<cutlass::float_e4m3_t>')
        text=text.replace('constexpr int AlignmentB  = 128;','constexpr int AlignmentB  = 16;')
    # helper.h is supplied by the pinned examples/common include directory.
    folder=ROOT/stage;folder.mkdir(exist_ok=True);(folder/'runner.cu').write_text(text)
print('GEMM_ARCH_RUNNERS_GENERATED',len(sources))
