from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
entries={
'step0_split_five':('拆分和中间张量往返','物理split QKV后分别Q/K norm和Q/K rope，共五kernel，V在K rope时写目标。','FP32平方和，norm窄回输入dtype；cache为预选的每token[R/2,2]，FP32或输入dtype。'),
'step1_merged_two':('Q/K同构却分开发射','合并Q/K norm再合并Q/K rope，无split物化。','scratch只存Q/K归一化行；输入支持显式offset与stride。'),
'step2_block_fused':('norm写出再读给rope','一个CTA一个head，shared保留normalized行并执行旋转。','规约与归一化后各有CTA屏障。普通heads维度64/128/256均实例验证。'),
'step3_warp_head':('小行block同步和CTA调度','一个warp负责d64/128，pack4一次64bit读写，5步xor规约及partner shuffle。','d256两warp/head，跨warp shared partial/normed和屏障，tail head的所有线程仍参加barrier。模型配对NeoX/GPTJ为编译期bool。'),
'step4_layout_cache':('split/reshape/cache scatter的额外往返','共享warp内核以不同参数直接读取packed QKV或[q,gate,k,v]、任意row stride并直接输出head-major Q和paged K/V。','CacheT支持输入dtype/FP16/FP8，页表映射(seq,cache_pos/blocksize)到物理page；负slot和无效page不写。packed原地模式paged=2,q_head_major=2使用实际row stride且跳过V自拷贝。'),
'step5_grid_tuning':('block顺序及每CTA head数影响小batch','grid两种顺序与1/2/4/8warp配置，按测量选取。','112个配置逐位对拍同规约拆分基线；只在实测形状上做推荐，不宣称统一最佳。'),
'step6_sm90_pdl':('上游尾部与下游prologue串行','真实producer复制QKV、TriggerProgrammaticLaunchCompletion后执行独立tail计算；消费者cudaGridDependencySynchronize等待所需数据，再norm/rope。','cudaLaunchKernelEx启用programmaticStreamSerializationAllowed，CUDA12.9 SM90a编译。RTX4090未执行，验证脚本在其他架构明确退出。额外复制成本使demo不可等同真实生产上游融合收益。'),
'step7_variants':('模型位置编码和norm变体不可混用','Gemma、partial rotary、d256两级规约，以及GPU cache生成YaRN/LongRoPE/mRoPE两种sections。','cache生成位置为[T,3]，输出[T,R/2,2]；mRoPE contiguous按section拼接，interleaved轮转三个axis且遵守各自宽度。LongRoPE factors由调用者按上下文选好。YaRN beta过渡公式有54组独立检查。'),
'step8_projection_epilogue':('上游QKV投影写出后再norm/rope','CTA覆盖整个head，projection FP32累加窄化后留shared，直接norm+rope到目标布局，V直接输出。','真实SIMT dot实现，重点消除QKV中间张量。一次投影四段布局可用offset表达；gate投影未被独立物化消费，不作为gated-attention完整模型API。'),
'step9_attention_prologue':('QK归一化旋转后落HBM再attention读取','CTA内按需norm/rope Q/K到shared，直接WMMA QK，再online softmax和FP32输出累加。','MMA m16n16k16复制单query映射，输出没有norm Q/K全局张量。causal/GQA/d64/128/256均测试。重复计算各key norm开销大，属真实融合但不保证快于成熟FA。'),
'step10_compile_comparison':('编译器可能已经完成同类融合','实际torch.compile/Inductor运行QKnorm+rope，对比eager和native。','emulate_precision_casts=True仍不能保证归约次序逐位一致，BF16抵消点存在少量严格逐元素失败。记录maxabs/严格失败数量/归一化L2误差，不能把此对照标为bitexact正确实现。'),
}
timing_path=ROOT/'results/timings.json';timings=json.loads(timing_path.read_text()) if timing_path.exists() else []
for stage,(before,change,detail) in entries.items():
    folder=ROOT/stage;folder.mkdir(exist_ok=True)
    text=f'# {stage} 优化分析\n\n上一步瓶颈：{before}。\n\n实现与变化：{change}\n\n约束与取舍：{detail}\n\n'
    text+='## 复现\n\n```bash\ncd /root/cuda_ops/QKNormRoPE\nsource /root/cuda_ops/env.sh\n'
    if stage!='step10_compile_comparison':text+='bash build.sh '+stage+'\n'
    if stage=='step6_sm90_pdl':text+='flock -x /tmp/cuda_ops_gpu.lock python validate_pdl.py # 仅SM90运行\n'
    elif stage in ('step8_projection_epilogue','step9_attention_prologue'):text+='flock -x /tmp/cuda_ops_gpu.lock python validate_fusions.py\n'
    elif stage=='step10_compile_comparison':text+='MAX_JOBS=1 TORCHINDUCTOR_COMPILE_THREADS=1 flock -x /tmp/cuda_ops_gpu.lock python benchmark_compile.py\n'
    else:
        text+='flock -x /tmp/cuda_ops_gpu.lock python validation.py --stage '+stage+'\nflock -x /tmp/cuda_ops_gpu.lock python validate_variants.py\nflock -x /tmp/cuda_ops_gpu.lock python benchmark_timings.py\n'
        if stage=='step5_grid_tuning':text+='flock -x /tmp/cuda_ops_gpu.lock python benchmark_grid.py\n'
        if stage=='step7_variants':text+='flock -x /tmp/cuda_ops_gpu.lock python validate_variants.py\n'
    text+='```\n\n'
    text+='状态：已实现、已编译；'+('当前SM89未运行，待Hopper验证。\n' if stage=='step6_sm90_pdl' else '已在RTX4090运行；编译器对照的数值差异单独记录。\n')
    rows=[r for r in timings if r['stage']==stage and r['dtype']=='torch.bfloat16']
    if rows:
        text+='\n## BF16 Hq32/Hk8/d128实测\n\n| T | 本步ms | 五kernel ms | 加速比 |\n|---|---|---|---|\n'
        for r in rows:
            base=next(b for b in timings if b['stage']=='step0_split_five' and b['dtype']==r['dtype'] and b['m']==r['m'])
            text+=f"| {r['m']} | {r['median_ms']:.6f} | {base['median_ms']:.6f} | {base['median_ms']/r['median_ms']:.3f}x |\n"
    text+='\n事件在CUDA Graph内部，5次预热后保留15/20个原始样本。它是该链路的热缓存条件kernel测量，不是整模型端到端收益。硬件计数器因ERR_NVGPUCTRPERM未获得，不报告伪造DRAM流量。\n'
    (folder/'ANALYSIS.md').write_text(text)
print('QKR_ANALYSES',len(entries))
