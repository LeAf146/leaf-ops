"""Build stage analyses from measured records, never inferred hardware counters."""
from pathlib import Path
import csv,json
TEST_ROOT = Path(__file__).resolve().parent
ROOT = TEST_ROOT.parents[1] / 'AddRMSNorm'
RESULTS = TEST_ROOT / 'results'
RESULTS.mkdir(exist_ok=True)

entries={
'step0_naive_3kernel':('三次发射与全局中间平方和','分别计算残差、FP32平方和、归一化；三 kernel 是所有后续阶段的语义基线。','x+r 先窄回 FP16/BF16，平方和读取保存残差；两个输出分别为原地 x 和 residual。一次性 scratch[M] 由调用者分配。','理论数据通路 6H，另有权重读取和scratch；不能把它当作 DRAM 计数器。'),
'step1_add_sumsq':('add 后重新读残差计算平方和','将残差更新与平方和累积合并，第二 kernel 执行归一化。','直接在寄存器中对已经舍入的残差值求平方，避免与朴素阶段产生数值语义漂移。','两次发射，理论数据通路5H；实际L2行为未采集。'),
'step2_fused_two_pass':('两个 kernel 的中间scratch与启动开销','一CTA一行，第一趟更新残差并归约，第二趟重新读取残差归一化。','warp shuffle + shared 两级FP32归约；block同步确保残差更新在重读之前完成。','全局指令流量仍有第二趟读取；只有缓存命中时才能接近4H DRAM流量，当前无硬件计数器不得断言。'),
'step3_vector_policy':('16位标量访存的指令数量','128位pack8装载/写回，并检查宽度、行步长与三个指针的16字节对齐；不满足时真实标量路径处理。','按行数选择最大1024/256线程；policy=1固定最大1024以保持跨batch规约次序。固定的是针对同一H的策略，实际线程数不超过有效数据需要。','11008可以被8整除，教程把它列作非8倍数是错误示例；测试使用127、129与偏移1元素。'),
'step4a_register_resident':('第二趟重读残差','每线程保留4/8/16/32/64个FP32残差值，规约后直接使用。','整行最大16384，最多256线程。最初1024线程配高寄存器variant触发launch资源不足，已限制线程并重新验证。','寄存器并不免费：32元素variant使用198寄存器；占用率和标量指令使它在大H上退化，保留负收益结果。'),
'step4b_shared_resident':('寄存器驻留的资源压力','将舍入残差存入动态共享内存，规约后由shared读取输出。','共享需求2H字节；当前限制H<=24000，无需超过48KB动态共享上限。','shared读写与同步开销可能高于L1命中下的第二次全局读取；禁止假定减少DRAM流量必然加速。'),
'step4c_warp_rows':('block级规约与屏障','一warp一行，一CTA四行，所有累积与行内规约在寄存器和shuffle完成。','tail warp整体返回，不在部分lane上执行完整mask shuffle。不同warp处理不同输出行，无需block屏障。','H大时寄存器溢出：H=16384对应variant有1080字节spill stores/loads。该实现不能因变慢省略。'),
'step4d_redundant_warps':('跨warp规约与广播','四个warp分别读取整行并完整规约，各写不同的四分之一输出，避免跨warp求和。','原地接口须保留一次block屏障，防止某warp写回时另一个仍读取；独立outplace接口使用不同输出，真正不需要block屏障。','教程“冗余读取但完全原地且无同步”的描述存在读写竞态；这里明确接口差异而不复现竞态。重复读取是否命中L1未实测。'),
'step4e_vector_resident':('标量驻留版本访存指令过多','组合128bit向量访存与寄存器保留，按容量选择每线程pack个数。','仍保留标量fallback，保持同一舍入位置。对大H限制线程256，防止总寄存器超限。','它是根据前述负收益实测继续调优的组合版本；与step3接近时不宣称显著提升。'),
'step5_tma_pipeline':('大行数下搬运与计算串行','SM90a真实TMA三维tensor map装载与写回，1 producer warp + 8 consumer warps，两个stage及full/empty mbarrier握手，persistent CTA循环行。','TMA box={128,H/128,1}、128byte shared对齐。消费者256线程用named barrier，生产者预取后续stage。输出在shared中完成，proxy fence后TMA store，bulk wait确认源不再读取才复用。','CUDA12.9面向SM90a交叉编译通过；RTX4090 SM89不运行，正确性与性能待Hopper硬件验证。仅支持H%128==0,H<=16384、stride16B对齐。'),
'step6_fp8_quant':('单独norm输出再读取进行量化','同CTA在shared保留归一化输出，按128元素分组取amax，同时产出低精度norm、E4M3值和scale。','scale形状[ceil(H/128),round_up(M,4)]，column-major逻辑[M,group]、leading stride16byte对齐。尾组使用实际元素。scale=max(amax/448,1e-12)。','验证接受FP8<=1 ULP，因为除法的FP32舍入边界会影响tie。单独norm结果使用<=2 ULP标准；scale与保存norm的FP32参考一致。'),
'step7_norm_gemm':('独立norm输出张量的写出和下游读取','先得到残差及平方和，在GEMM mainloop乘gain，归一化因子推迟到epilogue，只写残差和GEMM最终输出。','两条真实路径：SIMT FMA 与TF32 WMMA m16n16k8；一个CTA覆盖行和全部N<=4096。TF32路径重复16行以适配WMMA片段，重点验证融合原理，并非高吞吐GEMM最佳形态。','数学折叠消除中间低精度norm舍入，语义是unrounded norm-GEMM；不能与先生成BF16 norm再GEMM宣称bit-exact。WMMA还包含TF32输入舍入，单独列容限。'),
}
allrows=[]
for f in RESULTS.glob('*timings.csv'):
    with f.open() as s:allrows+=list(csv.DictReader(s))
keyed={(r['stage'],r['dtype'],r['m'],r['h']):r for r in allrows}
for stage,(bottleneck,change,detail,limit) in entries.items():
    folder=ROOT/stage;folder.mkdir(exist_ok=True)
    high=stage=='step5_tma_pipeline'
    text=f'# {stage} 优化分析\n\n上一阶段瓶颈：{bottleneck}。\n\n实现：{change}\n\n具体约束：{detail}\n\n分析与限制：{limit}\n\n'
    text+='## 构建与验证\n\n```bash\ncd /root/cuda_ops/AddRMSNorm\nsource /root/cuda_ops/env.sh\nbash build_stages.sh '+stage+'\n'
    if stage.startswith(('step0','step1','step2','step3','step4')):
        text+='flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --stage '+stage+' --bench --full\n'
    elif high:
        text+='flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validate_tma.py  # 仅SM90硬件执行\n'
    else:text+='flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validate_fusions.py\n'
    text+='```\n\n'
    text+='状态：已实现、已编译验证；'+('当前硬件不支持，未实机运行。\n' if high else '已在RTX4090上验证。结果详见 [测试结果](../../tests/AddRMSNorm/results/)；不是在其他架构上的性能结论。\n')
    rows=[r for r in allrows if r['stage']==stage and r['dtype']=='torch.bfloat16' and r['h']=='4096']
    if rows:
        text+='\n## 实测BF16、H=4096（CUDA Graph内事件，20样本中位数）\n\n| M | 本阶段ms | 朴素阶段ms | 加速比 |\n|---|---|---|---|\n'
        for r in sorted(rows,key=lambda r:int(r['m'])):
            base=keyed.get(('step0_naive_3kernel',r['dtype'],r['m'],r['h']))
            if base:text+=f"| {r['m']} | {float(r['median_ms']):.6f} | {float(base['median_ms']):.6f} | {float(base['median_ms'])/float(r['median_ms']):.3f}x |\n"
    target=folder/'ANALYSIS.md'
    if target.exists():
        existing=target.read_text(encoding='utf-8')
        # Replace only the timing block, preserving prose, commands, and later sections.
        marker='## 实测BF16、H=4096'
        if marker in text:
            block=text[text.index(marker):].rstrip()+'\n'
            if marker in existing:
                begin=existing.index(marker)
                finish=existing.find('\n## ',begin+len(marker))
                existing=existing[:begin]+block+(existing[finish:] if finish>=0 else '')
            else:
                existing=existing.rstrip()+'\n\n'+block
            if existing != target.read_text(encoding='utf-8'):
                target.write_text(existing,encoding='utf-8')
    else:
        target.write_text(text,encoding='utf-8')
print('ANALYSES_WRITTEN',len(entries))
