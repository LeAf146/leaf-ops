# 验证软件 exp2 近似误差及部分软件指数、LPT 调度 attention 的结果和耗时。
import ctypes,json
import torch
from validation import ROOT,RESULTS,reference,measure
class Args(ctypes.Structure):
    _fields_=[(k,ctypes.c_void_p) for k in ('q','k','v','out','qlen','klen')]+[(k,ctypes.c_int) for k in ('B','H','Hk','M','N','D','causal')]+[('scale',ctypes.c_float)]
def main():
    torch.manual_seed(146);lib=ctypes.CDLL(str(ROOT/'step7b_partial_exp_lpt/operator.so'));fn=lib.partial_exp_forward;fn.argtypes=[ctypes.c_int,Args,ctypes.c_int,ctypes.c_int,ctypes.c_void_p];fn.restype=ctypes.c_int
    ex=lib.validate_exp2;ex.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];ex.restype=ctypes.c_int
    values=torch.linspace(-120,0,120001,device='cuda');out=torch.empty_like(values);assert ex(values.data_ptr(),out.data_ptr(),values.numel(),torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize();relative=((out-values.exp2()).abs()/values.exp2()).max();assert float(relative)<.000088,float(relative)
    records=[]
    for dtype in (torch.float16,torch.bfloat16):
        for M,N,D in ((7,31,64),(128,128,128),(1,1000,64),(256,256,64)):
            q=torch.randn((1,2,M,D),device='cuda',dtype=dtype)*.5;k=torch.randn((1,1,N,D),device='cuda',dtype=dtype)*.5;v=torch.randn_like(k);out=torch.empty((1,2,M,D),device='cuda');ql=torch.tensor([M],device='cuda',dtype=torch.int32);kl=torch.tensor([N],device='cuda',dtype=torch.int32);want=reference(q,k,v,ql,kl,True);a=Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),ql.data_ptr(),kl.data_ptr(),1,2,1,M,N,D,1,D**-.5)
            for fraction in (0,10,25,100):
                for lpt in (0,1):
                    def call():
                        rc=fn(1 if dtype==torch.float16 else 2,a,fraction,lpt,torch.cuda.current_stream().cuda_stream)
                        if rc:raise RuntimeError(rc)
                    call();torch.cuda.synchronize();torch.testing.assert_close(out,want,rtol=.0005,atol=.0002)
                    records.append({'dtype':str(dtype),'M':M,'N':N,'D':D,'fraction':fraction,'lpt':lpt,'max_abs':float((out-want).abs().max()),**measure(call),'status':'PASS'})
    (RESULTS/'partial-exp-validation.json').write_text(json.dumps({'polynomial_max_relative':float(relative),'attention':records},indent=2)+'\n');print('PARTIAL_EXP_LPT_PASS',len(records),'EXP_REL',float(relative))
if __name__=='__main__':main()
