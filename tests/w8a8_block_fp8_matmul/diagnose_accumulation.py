# 比较不同 FP8 GEMM 阶段随 K 变化的累加误差、归一化误差及余弦相似度。
import ctypes,json
import torch
from validation import *
torch.manual_seed(1);records=[]
for stage in STAGES[1:]:
    lib,fn=load(stage);handle=ctypes.c_void_p();assert lib.create_blas(ctypes.byref(handle))==0
    for k in (32,128,384,1024,4096):
        mode=0 if stage==STAGES[1] else 1 if stage==STAGES[2] else 2
        x=prepare(17,31,k,mode,torch.bfloat16);want=reference(x);rc=invoke(fn,x,handle);assert rc==0;torch.cuda.synchronize();got=x['out'].double()
        aa=x['a'].double();bb=x['b'][:31].double()
        if mode==0:aa*=x['sa'];bb*=x['sb']
        elif mode==1:aa*=x['sa'][:,None];bb*=x['sb'][:31,None]
        else:aa*=x['sa'][:,:17].t().repeat_interleave(128,1);bb*=x['sb'][:,:1].t().repeat_interleave(128,0)[:31].repeat_interleave(128,1)
        denom=aa.abs()@bb.abs().t();err=(got-want).abs()
        records.append({'stage':stage,'K':k,'max_abs':float(err.max()),'max_abs_over_sum_products':float((err/denom.clamp_min(1e-12)).max()),'normL2':float((got-want).norm()/want.norm()),'cos':float(torch.nn.functional.cosine_similarity(got.reshape(1,-1),want.reshape(1,-1)))})
    assert lib.destroy_blas(handle)==0
print(json.dumps(records,indent=2));(RESULTS/'accumulation-diagnostic.json').write_text(json.dumps(records,indent=2)+'\n')
