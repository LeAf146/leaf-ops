# 验证小批量 decode 权重复用 GEMM 的数值结果并记录耗时。
import ctypes,json
import torch
from validation import *

def main():
    torch.manual_seed(137);lib,fn=load('step17_decode_weight_reuse');handle=ctypes.c_void_p();assert lib.create_blas(ctypes.byref(handle))==0;records=[]
    for dtype in (torch.bfloat16,torch.float16):
        for m,n,k in ((1,1,1),(1,576,257),(7,129,127),(8,576,1024),(8,4096,4096)):
            x=prepare(m,n,k,2,dtype,pow2=False);want=reference(x).float()
            def call():
                rc=invoke(fn,x,handle)
                if rc:raise RuntimeError(rc)
            call();torch.cuda.synchronize();got=x['out'].float();cos=float(torch.nn.functional.cosine_similarity(got.reshape(1,-1),want.reshape(1,-1)));assert cos>=.999
            records.append({'stage':'step17_decode_weight_reuse','dtype':str(dtype),'M':m,'N':n,'K':k,'cosine':cos,'max_abs':float((got-want).abs().max()),**timing(call),'status':'PASS'})
    assert lib.destroy_blas(handle)==0;(RESULTS/'decode-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('DECODE_WEIGHT_REUSE_PASS',len(records))
if __name__=='__main__':main()
