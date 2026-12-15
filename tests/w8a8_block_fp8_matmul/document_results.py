# 汇总 FP8 GEMM 的数值与性能记录，生成逐阶段分析及实测推荐文档。
import json
from pathlib import Path
TEST_ROOT=Path(__file__).resolve().parent
ROOT=TEST_ROOT.parents[1]/'w8a8_block_fp8_matmul'
RESULTS=TEST_ROOT/'results'
items={
'step00_dequant_bf16':('预处理读写及BF16矩阵核性能','真实dequant A/B到预分配BF16 workspace，cuBLAS FP32 compute，FP32累加后转换输出。','额外HBM读写与预处理固定存在；作为正确性与无FP8硬件回退。','bash build.sh step00_dequant_bf16\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step00_dequant_bf16'),
'step01_fp8_tensor':('反量化流量和较低BF16 MMA峰值','真实PTX mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32，scale在K和后统一epilogue乘。','原生Ada SM89可执行。FP8有舍入，记录FP64参考cos/norm/绝对和归一化误差以及strict element mismatch。','bash build.sh step01_fp8_tensor\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step01_fp8_tensor'),
'step02_token_channel':('全局scale受离群值支配','per-row A/per-output-channel B，scale与K无关，逐输出scale外积提到epilogue。','输入scale独立，FP32 accumulator；记录实测寄存器scale开销。','bash build.sh step02_token_channel\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step02_token_channel'),
'step03_block_promotion':('scale在K轴变化','每四个K32 mma累加在FP32 partial，scaleA[m,g]*scaleB[nblock,g]用独立FFMA链promotion。','块128；A scale物理[Kgroups,Mpad]，B[Kgroups,NblocksPad]。','bash build.sh step03_block_promotion\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step03_block_promotion'),
'step04_persistent':('CTA逐tile调度','固定grid最多2CTA/SM，循环16x32 tile并做block promotion。','不预设persistent一定快；对8x576 decode与prefill各测。','bash build.sh step04_persistent\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step04_persistent'),
'step05_l2_swizzle':('B tile跨M block重复读','8个M tile分组并反序N/M分派，提高同一B tile近邻复用。','边界group保留bijective tile mapping；以匹配测试集报告差值。','bash build.sh step05_l2_swizzle\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step05_l2_swizzle'),
'step06_quant_precision':('A/B量化前一轮输入读写','实现tensor/row-channel/1x128x128 scale、E8M0 power2、FP32 upcast、固定正交paired Hadamard和FP8随机舍入。','134组；symmetric后cos门槛和scale布局原样记录。随机舍入固定seed逐位一致，多seed均值误差已测。','bash build.sh step06_quant_precision\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_quant.py'),
'step07_nvfp4':('FP8读取字节与scale动态范围','E2M1 packed nibble，E4M3 group scale，FP32 tensor secondary scale；含编/解码。','10组含BF16/FP16、K tail、nearest-code/bytes/cos。阶段本身非GEMM；step14接真实GEMM。','bash build.sh step07_nvfp4\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_nvfp4.py'),
'step08_upstream_fusions':('量化前读取、写回再由GEMM读取','单CTA融合AddRMSNorm(+residual/rms/gamma)、SiLU与乘支路、online attention QK-softmax-PV，输出E4M3/1x128 MN-major scales。','24组产物直接连step03 block-scale GEMM；接口支持所列D与形状，不冒称任意Python层适配。','bash build.sh step08_upstream_fusions\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fusions.py'),
'step09_async_pipeline':('K128块operand/scale搬运周期','SM89 cp.async双缓冲K/V，mma.sync后promotion并CTA持久化、tile swizzle。','18组实机；资源/吞吐需对照step03/4/5的匹配计时。','bash build.sh step09_async_pipeline\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage step09_async_pipeline'),
'step10_hopper_tma_wgmma':('细粒scale的SIMT提升吞吐','CUTLASS67 groupwise WGMMA/TMA，真实warp specialization、producer-consumer、FP32 promotion与融合epilogue。','SM90a编译成功；未在Hopper实机。','bash build_arch.sh\n# Hopper only\n./step10_hopper_tma_wgmma/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20'),
'step11_blackwell_groupwise':('TMA/WGMMA promotion与scale transport','CUTLASS81 blockwise/groupwise scaled tensor op、SM100 tcgen05/TMEM/2CTA。','SM100a交叉编译；未实机。','bash build_arch.sh\n# Blackwell only\n./step11_blackwell_groupwise/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20'),
'step12_blackwell_mxfp8':('自定义scale仍由软件promotion','CUTLASS72实例化MXFP8 E4M3/E8M0的原生block-scale tcgen05 MMA和cluster。','SM100a编译；未实机，不推断运行精度或性能。','bash build_arch.sh\n# Blackwell only\n./step12_blackwell_mxfp8/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20'),
'step13_blackwell_nvfp4':('NVFP4输入仍转换或软件反量化','CUTLASS72实例化原生NVFP4 E2M1+E4M3 scale tcgen05/TMEM。','SM100a编译；未实机。','bash build_arch.sh\n# Blackwell only\n./step13_blackwell_nvfp4/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20'),
'step14_nvfp4_twolevel_native':('NVFP4 packed weight/read回浮点','两级NVFP4 packed values和block scale适配CUTLASS真实native operand/layout，globalA*globalB传GEMM epilogue。','SM100a operator接口编译；输入scale reorder/运行正确性需硬件目标运行验证。','bash build_nvfp4_native.sh\n# Blackwell only\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_nvfp4_native.py'),
'step15_fused_rotation':('rotation与量化分成多个kernel','在upstream共享tile直接施以128 Hadamard后量化写scale，减少中间BF16/Hadamard buffer。','必须对A和B采用同一正交变换；12组上游融合GEMM通过。','bash build.sh step15_fused_rotation\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fused_rotation.py'),
'step16_fp8_output_bias_stochastic':('低精输出二次读写及随机舍入缺少融合','FP8 MMA到FP32寄存器累加，bias/activation、tile amax和stochastic E4M3量化原位epilogue写。','10组含尾部与seed重现；输入scale/scale外积只在epilogue生成输出量化scale。','bash build.sh step16_fp8_output_bias_stochastic\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fp8_output.py'),
'step17_decode_weight_reuse':('M很小时CTA不足及权重复读','一warp服务输出column，循环K、FP8权重每channel只global load一次，复用于所有M<=8 token，再reduce/promotion。','10组实机；只适用M<=8。不可用N大的prefill测试结果代表decode。','bash build.sh step17_decode_weight_reuse\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_decode.py\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/benchmark.py --stage step17_decode_weight_reuse'),
'step18_hopper_four_tma':('SFA/SFB CP.async producer瓶颈及scale未共用pipeline','CUTLASS67 mainloop改scale granularity/major layout使SFA/SFB都满足TMA predicate；A/B/SFA/SFB共同进TMA mbarrier ring stages，WGMMA消费者promotion。','自定义source override使用CUDA12.9 stage autocarveout，4路TMA阶段sm_90a编译成功；未在Hopper运行。','bash build_four_tma.sh\n# Hopper only\n./step18_hopper_four_tma/runner --m=1024 --n=1024 --k=1024 --verify --iterations=20')}
matched=json.loads((RESULTS/'gemm-matched-timings.json').read_text()) if (RESULTS/'gemm-matched-timings.json').exists() else []
for name,(bottleneck,change,trade,cmd) in items.items():
    folder=name
    d=ROOT/folder;d.mkdir(exist_ok=True)
    text=f'''# {folder} 阶段分析

上一阶段瓶颈：{bottleneck}。

具体实现：{change}

适用条件、性能风险：{trade}

## 构建与验证

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
{cmd}
```
'''
    rows=[x for x in matched if x['stage']==folder]
    if rows:
        text+='\n## 匹配形状CUDA-event中位数\n\n| dtype | M,N,K | ms | TFLOP/s | vs同形状朴素 | vs上一步 |\n|---|---:|---:|---:|---:|---:|\n'
        previous={ 'step00_dequant_bf16':None,'step01_fp8_tensor':'step00_dequant_bf16','step02_token_channel':'step01_fp8_tensor','step03_block_promotion':'step02_token_channel','step04_persistent':'step03_block_promotion','step05_l2_swizzle':'step04_persistent','step09_async_pipeline':'step05_l2_swizzle'}.get(folder)
        for x in rows:
            baseline=next(y for y in matched if y['stage']=='step00_dequant_bf16' and all(y[k]==x[k] for k in ('dtype','mode','M','N','K')))
            prev=next((y for y in matched if y['stage']==previous and all(y[k]==x[k] for k in ('dtype','mode','M','N','K'))),baseline)
            text+=f"| {x['dtype']} | {x['M']},{x['N']},{x['K']} | {x['median_ms']:.6f} | {x['useful_tflops']:.3f} | {baseline['median_ms']/x['median_ms']:.3f}x | {prev['median_ms']/x['median_ms']:.3f}x |\n"
    text+='\nGPU支持路径以实际event计时、参考比较、安全结果为准；CUTLASS SM90/100路径仅记录编译，目标运行命令需在对应硬件执行，绝不以build成功冒充运行验收。\n'
    (d/'ANALYSIS.md').write_text(text)
(RESULTS/'stage-index.json').write_text(json.dumps({'stage_count':len(items),'stages':list(items)},indent=2)+'\n')
print('GEMM_STAGE_ANALYSES',len(items))
