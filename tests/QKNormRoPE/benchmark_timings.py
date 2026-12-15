# 用 CUDA Graph 事件记录 QKNormRoPE 普通阶段在不同形状下的耗时样本。
import ctypes,json
from pathlib import Path
import torch
from validation import ROOT,RESULTS,Args,Params,case,load,invoke

def main():
    torch.manual_seed(146);records=[]
    for stage in ('step0_split_five','step1_merged_two','step2_block_fused','step3_warp_head','step4_layout_cache','step5_grid_tuning','step7_variants'):
        lib,fn=load(stage)
        for dtype in (torch.float16,torch.bfloat16):
            for m in (1,8,64,128,512,4096,16384):
                a,p,t=case(m=m,hq=32,hk=8,d=128,dtype=dtype,interleave=0,low=False)
                def call():
                    rc=invoke(fn,a,p,dtype)
                    if rc:raise RuntimeError(rc)
                call();torch.cuda.synchronize();g=torch.cuda.CUDAGraph();s=torch.cuda.Event(enable_timing=True,external=True);e=torch.cuda.Event(enable_timing=True,external=True)
                with torch.cuda.graph(g):s.record();call();e.record()
                vals=[]
                for i in range(20):g.replay();e.synchronize();vals.append(s.elapsed_time(e)) if i>=5 else None
                records.append({'stage':stage,'dtype':str(dtype),'m':m,'d':128,'median_ms':float(torch.tensor(vals).median()),'samples_ms':vals})
    (RESULTS/'timings.json').write_text(json.dumps(records,indent=2)+'\n');print('QKR_TIMINGS_PASS',len(records))
if __name__=='__main__':main()
