# 验证各 FP8 GEMM 阶段的 bias、ReLU 和 SiLU epilogue 数值结果。
import ctypes,json
import torch
from validation import *

def main():
    torch.manual_seed(137);records=[]
    for stage in STAGES:
        idx=STAGES.index(stage);modes=(0,1,2) if idx==0 else (0,) if idx==1 else (1,) if idx==2 else (2,)
        lib,fn=load(stage);handle=ctypes.c_void_p();assert lib.create_blas(ctypes.byref(handle))==0
        for dtype in (torch.bfloat16,torch.float16):
            for mode in modes:
                for act in (0,1,2):
                    x=prepare(17,129,257,mode,dtype,pow2=False);bias=torch.randn(129,device='cuda')*.2;want=reference(x,baseline=idx==0).float()+bias
                    if act==1:want=want.relu()
                    if act==2:want=torch.nn.functional.silu(want)
                    assert invoke(fn,x,handle,bias,act)==0;torch.cuda.synchronize();got=x['out'].float();cos=float(torch.nn.functional.cosine_similarity(got.reshape(1,-1),want.reshape(1,-1)));norm=float((got-want).norm()/want.norm().clamp_min(1e-10));assert cos>=.999 and norm<.006
                    records.append({'stage':stage,'dtype':str(dtype),'mode':mode,'activation':act,'cosine':cos,'normL2':norm,'max_abs':float((got-want).abs().max()),'status':'PASS'})
        assert lib.destroy_blas(handle)==0
    (RESULTS/'epilogue-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('GEMM_EPILOGUE_PASS',len(records))
if __name__=='__main__':main()
