# 扫描 SiLUAndMul 行拆分策略的耗时，并检查空维度与非法参数边界。
import json
import torch
from validation import RESULTS,ROOT,load,inputs,run
from benchmark_advanced import measure

def main():
    torch.manual_seed(146);records=[]
    lib,fn=load('step05_row_split')
    for dtype in (torch.bfloat16,torch.float16):
        for act in (0,4):
            for m in (1,8,128,512,8192):
                for d in (3584,7168,8192):
                    x,y,s=inputs(m,d,dtype)
                    for split in (1,2,4,8):
                        def call():
                            rc=run(fn,x,y,s,act=act,exp_mode=1,split=split)
                            if rc:raise RuntimeError(rc)
                        records.append({'dtype':str(dtype),'act':act,'m':m,'d':d,'split':split,**measure(call)})
    (RESULTS/'split-activation-timings.json').write_text(json.dumps(records,indent=2)+'\n')
    # Empty widths and invalid model parameter edges must not crash or silently run.
    for stage in ('step00_two_kernel','step01_scalar_fused','step02_vector128','step03_row_alignment','step05_row_split','step06_model_variants'):
        lib,fn=load(stage)
        x,y,s=inputs(3,0,torch.bfloat16);assert run(fn,x,y,s,split=1)==0
        x,y,s=inputs(3,128,torch.bfloat16)
        assert run(fn,x,y,s,act=1,limit=-1.)==1
        assert run(fn,x,y,s,act=3,beta=0.)==1
    print('SPLIT_SILU_GELU_TIMING_PASS',len(records),'EMPTY_AND_INVALID_PASS',flush=True)
if __name__=='__main__':main()
