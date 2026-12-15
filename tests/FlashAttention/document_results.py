# 汇总 attention 的实现路线、实测结果和架构限制，生成逐阶段分析文档。
import json,re
from pathlib import Path
TEST_ROOT=Path(__file__).resolve().parent
ROOT=TEST_ROOT.parents[1]/'FlashAttention'
RESULTS=TEST_ROOT/'results'
entries={
'step0_materialized':('S/P落HBM导致O(N²)流量','三个kernel计算QK、softmax、PV，显式保存FP32 scores和probability。','朴素参考；对照所有后续阶段。','bash build.sh step0_materialized\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --stage step0_materialized --bench'),
'step1_shared_allkv':('小N反复写读S/P','一次将所有K/V放入共享内存，完整score row片上归一化。','只适用于容量内的小N。超过dynamic shared opt-in返回-2，不改用别的算法冒充。','bash build.sh step1_shared_allkv\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --stage step1_shared_allkv --bench'),
'step2_online':('全部KV不能常驻','tile32流式装载KV，FP32 running max/l/O稳定更新。','Q/K点积及概率乘V为SIMT，展示算法而非Tensor Core性能。','bash build.sh step2_online\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --stage step2_online --bench'),
'step3_async_double':('同步装载造成计算空泡','16B cp.async预取、两个KV缓冲、Q和O寄存器、4lane一行。','未对齐或超shared容量明确拒绝。所有CTA线程共同等待缓冲就绪。','bash build.sh step3_async_double\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --stage step3_async_double --bench'),
'step4_nonmatmul':('softmax非矩阵指令','快速__expf、m不变不缩放O、最后一次除l、sequence tile并行。','状态FP32。实测不一定比上一步快，保留全部数据。','bash build.sh step4_nonmatmul\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --stage step4_nonmatmul --bench'),
'step4b_tensor_mma':('SIMT点积未利用矩阵核','固定CUTLASS41 SM80 Tensor Core GEMM-softmax-GEMM融合，GQA逐head零拷贝映射。','此实现P经shared，不能替代后续寄存器P教学阶段；M>N bottom-right causal上游unsigned diagonal限制显式返回801。','bash build.sh step4b_tensor_mma\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_tensor.py'),
'step4c_register_p_mma':('P片上共享写读','原生PTX mma.sync m16n8k16：QK累加器映射的P直接打包成PV的A寄存器片段。','P完全不落shared/global；FP16/BF16概率输入MMA有窄化误差，验收另设容限。Q和O留寄存器。','bash build.sh step4c_register_p_mma\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_register_p.py'),
'step4d_register_p_async':('寄存器P版本KV仍从全局重复读','在上一步真实MMA基础上组合双缓冲cp.async，使同CTA四warp共享KV tile。','P仍不落地；16B源对齐、D64/128。8192形状相对4c明显提升，但慢于成熟CUTLASS特化。','python prepare_register_p_async.py\nbash build.sh step4d_register_p_async\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_register_p.py --stage step4d_register_p_async'),
'step5a_hopper_tma':('手写地址与cp.async发射','SM90 TMA descriptor及WGMMA的固定64x128x64 collective。','CUDA12.9 SM90a编译，RTX4090不运行。','bash build_arch.sh\n# Hopper only\n./step5a_hopper_tma/runner --b=1 --h=4 --q=256 --k=256 --verify --iterations=20'),
'step5b_hopper_cooperative':('MMA和softmax角色混合','TMA load角色与consumer warpgroup分离，named barrier，setmaxnreg再分配。','固定D128/tile128x128；真实CUTLASS88 cooperative。仅编译。','bash build_arch.sh\n# Hopper only\n./step5b_hopper_cooperative/runner --b=1 --h=4 --q=256 --k=256 --verify --iterations=20'),
'step5c_hopper_pingpong':('同consumer等待MMA/softmax','两数学warpgroup ping-pong，预取和独立同步。','固定D128，SM90a编译，未实机。','bash build_arch.sh\n# Hopper only\n./step5c_hopper_pingpong/runner --b=1 --h=4 --q=256 --k=256 --verify --iterations=20'),
'step6_hopper_fp8':('FP8离群值及操作数布局','双侧一致Hadamard、per-row QK E4M3和scale；recipe_native将scale应用于WGMMA分数，V转置量化与最终dequant。','配方18组在SM89验证；真实WGMMA与逐行scale接口SM90a编译。V采用每head全局scale，QK每行。接口逐head同步，不支持并发调用metadata；不宣称该教学wrapper高性能。','bash build.sh step6_hopper_fp8\nbash build_arch.sh\nbash build_fp8_recipe_native.sh\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_fp8_recipe.py\n# Hopper only\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_fp8_native.py'),
'step7a_blackwell_tmem':('矩阵单元加速后softmax校正瓶颈','tcgen05、TMEM累加器与P传递、独立correction warpgroup、persistent grid。','固定256x128x128；SM100a编译，不在SM89运行。','bash build_blackwell.sh\n# SM100 only\n./step7a_blackwell_tmem/runner --b=1 --h=8 --h_k=2 --q=512 --k=512 --causal --verify --iterations=20'),
'step7b_partial_exp_lpt':('MUFU占用及causal长尾','Cody-Waite range reduction+IEEE指数拼装+Horner三次，10/25%元素软件exp，其余硬件；条件rescale和长tile优先。','独立64组精度/计时；fit_exp2保留拟合过程，设备端最大相对误差7.4879e-5。100%作为负收益候选也保留。','bash build.sh step7b_partial_exp_lpt\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_partial_exp.py'),
'step7c_twocta_deterministic':('一个CTA顺序处理全部K','两CTA独立online softmax，保存(m,l,O)后固定次序稳定merge。','这是算法split-K，明确不同于原生2SM MMA。20组精度/确定性/计时，额外partial流量和launch可能变慢。','bash build.sh step7c_twocta_deterministic\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/benchmark_splitk.py'),
'step7d_native_two_sm':('原生2SM共享MMA资源','真实CUTLASS77 2SM MLA collective；regular适配将C=[K,V,0]、Qlatent=[Q,0,0]，从PV latent输出中取V区间。','SM100a编译，6组嵌入数学实机。普通MHA/GQA/Hdim<=256可映射；causal逐query改变有效KV长度，额外填充/分配/launch使它偏教学，不宣称相同吞吐。','bash build_two_sm.sh\nnvcc -std=c++17 -O2 -arch=sm_89 -shared -Xcompiler=-fPIC step7d_native_two_sm/regular_pack.cu -o step7d_native_two_sm/packing-sm89.so\n# SM100 runs native; SM89 only validates embedding\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_two_sm.py'),
'step7e_blackwell_integrated':('单独算法比较未进入TMEM关键路径','在真实TMEM softmax中替换25% exp，correction只在warp需要时执行TMEM rescale，persistent LPT反序Q+8head轮转swizzle。','CUDA12.9 SM100a编译；head swizzle120组双射检查。未在SM100实机，不能报性能。所有TMEM指令在完整warp内一致执行。','bash build_integrated_blackwell.sh\npython ../tests/FlashAttention/validate_scheduler.py\n# SM100 only\n./step7e_blackwell_integrated/runner --b=1 --h=8 --h_k=2 --q=512 --k=512 --causal --verify --iterations=20\n./step7e_blackwell_integrated/runner --b=2 --h=8 --h_k=2 --varlen --varlen-q=127:257 --varlen-k=129:259 --causal --verify --iterations=20'),
'step8a_backward_atomic':('backward多CTA写同梯度','先计算dS=P*(dO*V-dO*O)*scale，然后按query-key原子累积dQ/dK/dV。','FP64 autograd12组；原子顺序可不确定。这里显式提供P和O输入，便于阶段比较。','bash build.sh step8a_backward_atomic\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_backward.py --stage step8a_backward_atomic'),
'step8b_backward_pairkeys':('每key一次dQ atomic','每block处理相邻两key，dQ局部相加后一次atomic，dK/dV保留原子。','dQ原子次数ceil(N/2)，真实减少；不是跨CTA协作，后续有cluster版本。','bash build.sh step8b_backward_pairkeys\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_backward.py --stage step8b_backward_pairkeys'),
'step8c_backward_deterministic':('原子非确定性','每dQ按key固定顺序，每dK/dV按GQA和query固定顺序，无atomic。','12组FP64 autograd且重复逐位一致；小shape可能快，大shape未必，记录真实时延。','bash build.sh step8c_backward_deterministic\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_backward.py --stage step8c_backward_deterministic'),
'step8d_cluster_pairkeys':('两CTA写同一dQ','原生cluster双CTA通过distributed shared合并贡献，rank0一次atomic，两次cluster.sync保证生命周期。','SM100a编译；未运行。它展示两CTA减半dQ原子的真实协作，不声称该dot循环使用tcgen05。','bash build.sh step8d_cluster_pairkeys\n# SM100 only\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_backward.py --stage step8d_cluster_pairkeys'),
}
arch={'step5a_hopper_tma','step5b_hopper_cooperative','step5c_hopper_pingpong','step7a_blackwell_tmem','step7d_native_two_sm','step7e_blackwell_integrated','step8d_cluster_pairkeys'}
full=json.loads((RESULTS/'full8192-validation.json').read_text()) if (RESULTS/'full8192-validation.json').exists() else []
back=json.loads((RESULTS/'backward-validation.json').read_text()) if (RESULTS/'backward-validation.json').exists() else []
for stage,(bottleneck,change,detail,command) in entries.items():
    folder=ROOT/stage;folder.mkdir(exist_ok=True)
    status='已实现、已目标架构编译；当前SM89不运行，正确性和性能待相应硬件。' if stage in arch else '已实现、已编译并在RTX4090运行验证。'
    if stage=='step6_hopper_fp8':status='量化/旋转/布局已实机；WGMMA原生接口已SM90a编译，未实机。'
    text=f'# {stage} 优化分析\n\n上一阶段瓶颈：{bottleneck}。\n\n代码变化与原理：{change}\n\n适用条件与取舍：{detail}\n\n状态：{status}\n\n## 构建与验证\n\n```bash\ncd /root/cuda_ops/FlashAttention\nsource /root/cuda_ops/env.sh\n{command}\n```\n'
    rows=[r for r in full if r['stage']==stage]
    if rows:
        text+='\n## 8192完整prefill，d128，单头causal\n\n| dtype | ms | 对朴素加速 | 对前一步加速 |\n|---|---|---|---|\n'
        order=['step0_materialized','step2_online','step3_async_double','step4_nonmatmul','step4b_tensor_mma','step4c_register_p_mma','step4d_register_p_async'];idx=order.index(stage)
        for r in rows:
            baseline=next(x for x in full if x['stage']=='step0_materialized' and x['dtype']==r['dtype']);prev=next((x for x in full if idx and x['stage']==order[idx-1] and x['dtype']==r['dtype']),baseline)
            text+=f"| {r['dtype']} | {r['median_ms']:.6f} | {baseline['median_ms']/r['median_ms']:.3f}x | {prev['median_ms']/r['median_ms']:.3f}x |\n"
    rows=[r for r in back if r['stage']==stage and r['dtype']=='torch.bfloat16']
    if rows:
        text+='\n## BF16 backward实测\n\n| B,H,Hk,M,N,D / causal | ms | 对atomic基线加速 |\n|---|---|---|\n'
        for r in rows:
            baseline=next(x for x in back if x['stage']=='step8a_backward_atomic' and all(x[k]==r[k] for k in ('dtype','B','H','Hk','M','N','D','causal')))
            text+=f"| {','.join(str(r[k]) for k in ('B','H','Hk','M','N','D'))}/{r['causal']} | {r['median_ms']:.6f} | {baseline['median_ms']/r['median_ms']:.3f}x |\n"
    path=RESULTS/f'{stage}-timings.json'
    if path.exists():
        rows=[r for r in json.loads(path.read_text()) if r['dtype']=='torch.bfloat16']
        text+='\n## BF16小/中尺寸（H2/Hk1，D64，causal）\n\n| M,N | ms |\n|---|---|\n'
        for r in rows:text+=f"| {r['M']},{r['N']} | {r['median_ms']:.6f} |\n"
    output=folder/'ANALYSIS.md'
    generated=text
    if output.exists():
        existing=output.read_text(encoding='utf-8')
        for heading in ('8192完整prefill，d128，单头causal','BF16 backward实测','BF16小/中尺寸（H2/Hk1，D64，causal）'):
            pattern=r'(?ms)^## '+re.escape(heading)+r'\n.*?(?=^## |^原始样本、|\Z)'
            match=re.search(pattern,generated)
            if match:
                section=match.group(0).rstrip()+'\n'
                if re.search(pattern,existing):existing=re.sub(pattern,lambda _:section,existing)
                else:existing=existing.rstrip()+'\n\n'+section
        text=existing
    output.write_text(text,encoding='utf-8')
(RESULTS/'stage-index.json').write_text(json.dumps({'stages':list(entries),'count':len(entries)},indent=2)+'\n')
print('FA_ANALYSES',len(entries))
