# 汇总 SiLUAndMul 的实测结果，生成各阶段的分析与复现说明。
from pathlib import Path
import json,re
TEST_ROOT=Path(__file__).resolve().parent
ROOT=TEST_ROOT.parents[1]/'SiluAndMul'
RESULTS=TEST_ROOT/'results'
entries={
'step00_two_kernel':('激活与乘法分别发射','将gate激活先窄回输入dtype存scratch[M,d]，再读up相乘。','两kernel的理论数据访问为5d（读gate写scratch读scratch读up写out），原文写4d少计了一次。仅narrow=1；narrow=0显式拒绝。'),
'step01_scalar_fused':('中间scratch与第二次launch','标量grid跨所有输出元素，读取对应gate/up后直接写输出。','三种布局地址显式区分。narrow=1匹配PyTorch拆分舍入位置，narrow=0保留独立精度分支。'),
'step02_vector128':('16bit标量访存指令数量','pack8使每线程128bit读写，half2/bf162转float2后成对激活。','该阶段专门测试对齐快路径：d/stride为8倍数且指针16B对齐，interleaved不支持并显式拒绝；下一步添加安全fallback。'),
'step03_row_alignment':('flat调度与未对齐输入','一行一CTA，适用时128bit；非对齐、tail、interleaved自动执行真实标量内核。','同时检查输入输出指针与行stride，不以contiguous代替指针对齐。min(max32,1024,roundup(d/8))线程。'),
'step04_vector256':('128bit每条指令元素数有限','CUDA12.9内联PTX ld/st.global.v8.b32，16个16bit元素一次访问。','SM100a编译通过，SASS有LDG.E.ENL2.256/STG.E.ENL2.256；当前4090不运行。要求SM100、M>128、32B指针和stride对齐、d%16=0。不静默回退。'),
'step05_row_split':('小M只有少数CTA','将每行拆为split连续分段，每个CTA128线程。','split={1,2,4,8}全部实测；范围1..64。gate/up两段地址依布局获取，不跨行误读。'),
'step06_model_variants':('模型公式与精度差异被简单融合掩盖','一warp一行，多warp多行，支持clamp/beta、GPTOSS alpha、Kimi situ、GELU tanh、masked MoE。','三种exp分别精确expf、__expf、ex2.approx.ftz；SiLU精准expf路径逐位对拍PyTorch，fast版本记录差异。GELU负饱和尾部用绝对误差并记录ULP。'),
'step07_fp8_quant':('激活写bf16再重读量化','一warp一组同时计算激活、amax、scale与FP8，支持64/128组与row/column-major scales。','转置scale leading dimension必须4float倍数；尾部合法，valid token不写无效行。FP8<=1 ULP，对比独立FP64激活参考。'),
'step08_four_stage_quant':('组装载与激活量化串行','四组cp.async环形缓冲预取gate/up，128线程__launch_bounds__(128,2)，分组amax后量化。','wait_group根据剩余组数调整，所有stage消费完成syncthreads后复用，支持1/2/3/4/5组短行测试。此快路径d整组、half-split/reversed、16B输入对齐；unsupported显式拒绝。'),
'step09_gemm_epilogue':('上游投影2d中间张量写读','一个CTA同时持有16x16 gate/up双累加，在epilogue执行SwiGLU只写d。','shared分块K32，投影FP32累加，再窄化投影/激活以遵守输入dtype。SIMT实现保留完整上游融合形态；不宣称比成熟tensorcore GEMM快。'),
'step10_weight_interleave':('gate/up成对元素不在相邻权重列','提供真实GPU权重重排kernel，后续GEMM按交错权重取gate/up并epilogue融合。','重排是离线一次成本，性能比较不含每次重排；测试独立核对权重每个元素映射。CTA同时覆盖一对gate/up。'),
'step11_moe_gemm':('多专家路由后中间激活落地','grid.z为专家，按每token专家ID选择对应投影并在CTA内激活。','无效token跳过写入但参与block屏障；尚未sorted专家的通用路由会有冗余block，实际负收益也保存。'),
'step12_quant_gemm':('融合投影后仍需要独立量化','双projection累加和激活在同kernel后直接生成FP8与packed E2M1 FP4。','FP8每128 scale，FP4每16 E4M3 block scale加per-tensor FP32二级scale；软件E2M1最近偶数舍入，可在SM89运行。不是声称4090具有Blackwell原生FP4 MMA。此阶段同时输出两种格式，计时不能当单格式性能。'),
'step13_compile_comparison':('手写kernel收益可能已被编译器实现','torch.compile(fullgraph,dynamic)对F.silu(gate)*up生成真实Inductor/Triton代码。','编译线程1，计时排除首次编译；对照eager和本项目row CTA，不能把kernel局部比率推作模型端到端速度。'),
}
advanced_path=RESULTS/'advanced-timings.json';advanced=json.loads(advanced_path.read_text()) if advanced_path.exists() else {}
for stage,(bottleneck,change,detail) in entries.items():
    folder=ROOT/stage
    target=folder/'ANALYSIS.md'
    if not target.exists():continue
    text=f'# {stage} 优化分析\n\n上一步瓶颈：{bottleneck}。\n\n改动与原理：{change}\n\n条件与限制：{detail}\n\n'
    text+='## 复现\n\n```bash\ncd /root/cuda_ops/SiluAndMul\nsource /root/cuda_ops/env.sh\n'
    if stage!='step13_compile_comparison':text+='bash build.sh '+stage+'\n'
    if stage=='step04_vector256':text+='flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_sm100.py  # 仅SM100运行\n'
    elif stage in ('step07_fp8_quant','step08_four_stage_quant'):text+='flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_quant.py\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/benchmark_advanced.py\n'
    elif stage in ('step09_gemm_epilogue','step10_weight_interleave','step11_moe_gemm'):text+='flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_gemm.py\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/benchmark_advanced.py\n'
    elif stage=='step12_quant_gemm':text+='flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_quant_gemm.py\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_contracts.py\n'
    elif stage=='step13_compile_comparison':text+='flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/benchmark_advanced.py\n'
    else:text+='flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validation.py --stage '+stage+' --bench\n'
    text+='```\n\n'
    text+='状态：已实现、已编译；'+('SM100a专属，4090未运行，性能与正确性待目标硬件验证。\n' if stage=='step04_vector256' else 'RTX4090实机验证，原始记录在../../tests/SiluAndMul/results。\n')
    timing_file=RESULTS/f'{stage}-timings.json'
    if timing_file.exists():
        rows=[r for r in json.loads(timing_file.read_text()) if r['dtype']=='torch.bfloat16' and r['d']==7168]
        basefile=RESULTS/'step00_two_kernel-timings.json';base=json.loads(basefile.read_text())
        text+='\n## BF16 d7168 实测\n\n| M | split | 本步ms | 朴素ms | 加速比 |\n|---|---|---|---|---|\n'
        for r in rows:
            br=next(b for b in base if b['dtype']==r['dtype'] and b['m']==r['m'] and b['d']==r['d'])
            text+=f"| {r['m']} | {r['split']} | {r['median_ms']:.6f} | {br['median_ms']:.6f} | {br['median_ms']/r['median_ms']:.3f}x |\n"
    rows=[r for r in advanced.get('gemm',[]) if r['stage']==stage and r['dtype']=='torch.bfloat16']
    if rows:
        text+='\n## 融合与未融合投影参考链\n\n| M,K,d | 融合ms | 参考链ms | 加速比 |\n|---|---|---|---|\n'
        for r in rows:text+=f"| {r['m']},{r['k']},{r['d']} | {r['fused']['median_ms']:.6f} | {r['unfused_torch']['median_ms']:.6f} | {r['unfused_torch']['median_ms']/r['fused']['median_ms']:.3f}x |\n"
    quantrows=[r for r in advanced.get('quant',[]) if r['stage']==stage and r['dtype']=='torch.bfloat16' and r['group']==128 and r['transpose']]
    if quantrows:
        text+='\n## FP8 group128转置scale的链路实测\n\n| M,d | 融合ms | 未融合PyTorch ms | 加速比 |\n|---|---|---|---|\n'
        for r in quantrows:text+=f"| {r['m']},{r['d']} | {r['fused']['median_ms']:.6f} | {r['unfused_torch']['median_ms']:.6f} | {r['unfused_torch']['median_ms']/r['fused']['median_ms']:.3f}x |\n"
    if stage=='step13_compile_comparison':
        text+='\n## 编译器融合对照（BF16）\n\n| M,d | compiled ms | eager ms | native ms |\n|---|---|---|---|\n'
        for r in advanced.get('compile',[]):
            if r['dtype']=='torch.bfloat16':text+=f"| {r['m']},{r['d']} | {r['median_ms']:.6f} | {r['eager']['median_ms']:.6f} | {r['native']['median_ms']:.6f} |\n"
    if stage=='step05_row_split':text+='\n额外SiLU/GELU×FP16/BF16×M{1,8,128,512,8192}×d{3584,7168,8192}×split{1,2,4,8}共240组结果在../../tests/SiluAndMul/results/split-activation-timings.json。不能将某种激活的最佳split强加给另一种。\n'
    old=target.read_text(encoding='utf-8')
    generated=re.findall(r'(?ms)^## (?:BF16 d7168 实测|融合与未融合投影参考链|FP8 group128转置scale的链路实测|编译器融合对照（BF16）)\n.*?(?=^## |\Z)',text)
    for section in generated:
        title=section.splitlines()[0]
        pattern=r'(?ms)^'+re.escape(title)+r'\n.*?(?=^## |\Z)'
        # Keep any prose following the generated table, including future notes.
        table_section=section.split('\n\n额外')[0].rstrip()+'\n'
        match=re.search(pattern,old)
        if match:
            previous=match.group()
            lines=previous.splitlines(keepends=True)
            last=max((i for i,line in enumerate(lines) if line.startswith('|')),default=len(lines)-1)
            tail=''.join(lines[last+1:])
            old=old[:match.start()]+table_section+tail+old[match.end():]
        else:old=old.rstrip()+'\n\n'+table_section
    target.write_text(old,encoding='utf-8',newline='\n')
print('STAGE_ANALYSES',len(entries))
