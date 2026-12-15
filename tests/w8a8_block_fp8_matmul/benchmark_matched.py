# 在明确匹配的量化模式下比较 FP8 GEMM 阶段与反量化基线的耗时和有效吞吐。
import ctypes,json
import torch
from validation import *

def main():
    torch.manual_seed(137);records=[]
    for stage in STAGES:
        variant=STAGES.index(stage);lib,fn=load(stage);handle=ctypes.c_void_p();assert lib.create_blas(ctypes.byref(handle))==0
        modes=(0,1,2) if variant==0 else (0,) if variant==1 else (1,) if variant==2 else (2,)
        for dtype in (torch.bfloat16,torch.float16):
            for mode in modes:
                for m,n,k in ((1,128,1024),(8,576,1024),(128,1024,1024),(1024,1024,1024),(4096,1024,1024)):
                    x=prepare(m,n,k,mode,dtype,pow2=False)
                    def call():
                        rc=invoke(fn,x,handle)
                        if rc:raise RuntimeError(rc)
                    call();torch.cuda.synchronize();rec={'stage':stage,'dtype':str(dtype),'mode':mode,'M':m,'N':n,'K':k,**timing(call)};rec['useful_tflops']=2*m*n*k/(rec['median_ms']*1e9);records.append(rec)
        assert lib.destroy_blas(handle)==0;print(stage,'MATCHED_REGIME_BENCHMARKED',flush=True)
    (RESULTS/'gemm-matched-timings.json').write_text(json.dumps(records,indent=2)+'\n');print('MATCHED_REGIME_TIMINGS',len(records))
if __name__=='__main__':main()
