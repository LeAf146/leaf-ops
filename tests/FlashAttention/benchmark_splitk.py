# 验证 split-K attention 的数值结果和重复确定性，并记录不同形状的耗时。
import ctypes,json
import torch
from validation import ROOT,RESULTS,reference,measure
from validate_partial_exp import Args

def main():
    torch.manual_seed(146);lib=ctypes.CDLL(str(ROOT/'step7c_twocta_deterministic/operator.so'));fn=lib.split_attention
    fn.argtypes=[ctypes.c_int,Args,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p];fn.restype=ctypes.c_int;records=[]
    for dtype in (torch.float16,torch.bfloat16):
        for M,N,D in ((1,128,64),(7,31,64),(31,7,128),(128,128,128),(1,8192,128)):
            for causal in (0,1):
                q=torch.randn((1,2,M,D),device='cuda',dtype=dtype)*.5;k=torch.randn((1,1,N,D),device='cuda',dtype=dtype)*.5;v=torch.randn_like(k);out=torch.empty(q.shape,device='cuda');ql=torch.tensor([M],device='cuda',dtype=torch.int32);kl=torch.tensor([N],device='cuda',dtype=torch.int32);parts=torch.empty((1,2,M,2,D),device='cuda');stats=torch.empty((1,2,M,2,2),device='cuda');a=Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),ql.data_ptr(),kl.data_ptr(),1,2,1,M,N,D,causal,D**-.5)
                def call():
                    rc=fn(1 if dtype==torch.float16 else 2,a,parts.data_ptr(),stats.data_ptr(),torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                call();torch.cuda.synchronize();want=reference(q,k,v,ql,kl,causal);torch.testing.assert_close(out,want,rtol=.0002,atol=2e-5)
                saved=out.clone();call();torch.cuda.synchronize();assert torch.equal(out,saved)
                records.append({'dtype':str(dtype),'M':M,'N':N,'D':D,'causal':causal,'max_abs':float((out-want).abs().max()),**measure(call),'status':'PASS'})
    (RESULTS/'splitk-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('SPLITK_VALIDATION_TIMING_PASS',len(records))
if __name__=='__main__':main()
