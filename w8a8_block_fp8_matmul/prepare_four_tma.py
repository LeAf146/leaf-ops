# 生成同时搬运矩阵与两侧缩放因子的 Hopper 四路 TMA GEMM 本地头文件和运行程序。
from pathlib import Path
root=Path(__file__).resolve().parent;stage=root/'step18_hopper_four_tma';stage.mkdir(exist_ok=True)
name='sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp'
header=(root/'reference/collectives'/name).read_text()
header=header.replace('ScaleMsPerTile >= ScaleTmaThreshold && ScaleNsPerTile < ScaleTmaThreshold && MMajorSFA','ScaleMsPerTile >= ScaleTmaThreshold && MMajorSFA').replace('ScaleNsPerTile >= ScaleTmaThreshold && ScaleMsPerTile < ScaleTmaThreshold && NMajorSFB','ScaleNsPerTile >= ScaleTmaThreshold && NMajorSFB')
folder=stage/'override/cutlass/gemm/collective';folder.mkdir(parents=True,exist_ok=True);(folder/name).write_text(header)
source=(root/'vendor/cutlass-examples/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling/67_hopper_fp8_warp_specialized_gemm_with_groupwise_scaling.cu').read_text()
source=source.replace('constexpr int ScaleGranularityN = 128;','constexpr int ScaleGranularityN = 1;').replace('cute::GMMA::Major::MN, cute::GMMA::Major::K','cute::GMMA::Major::MN, cute::GMMA::Major::MN')
old='  initialize_scale_tensor(blockscale_tensor_B.host_view(), dist_scaleB, seed + 2026);'
new=old+'''
  // Physically replicate each logical128x128 weight-block scale over128
  // N channels. The expanded MN-major vector is TMA-loadable along with SFA.
  auto expanded_sb = cute::make_tensor(blockscale_tensor_B.host_data(), layout_SFB);
  for(int batch=0;batch<options.l;batch++) for(int group=0;group<options.k/128;group++)
    for(int col=0;col<options.n;col++) expanded_sb(col,group*128,batch)=expanded_sb((col/128)*128,group*128,batch);
'''
assert old in source;source=source.replace(old,new,1)
# Preserve StageCountAutoCarveout: this builder has no explicit StageCount overload.
(stage/'runner.cu').write_text(source)
print('HOPPER_FOUR_TMA_GENERATED')
