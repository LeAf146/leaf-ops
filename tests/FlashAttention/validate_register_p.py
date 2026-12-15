# 验证寄存器驻留 P 的 attention 阶段在变长、因果和边界形状下的结果、重复性及耗时。
import ctypes,json,argparse
import torch
from validation import ROOT,RESULTS,reference,measure
from validate_partial_exp import Args

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',default='step4c_register_p_mma');args=parser.parse_args()
    torch.manual_seed(146);lib=ctypes.CDLL(str(ROOT/args.stage/'operator.so'));fn=lib.register_p_attention
    fn.argtypes=[ctypes.c_int,Args,ctypes.c_void_p];fn.restype=ctypes.c_int;records=[]
    for dtype in (torch.float16,torch.bfloat16):
        for B,H,Hk,M,N,D in ((1,2,1,1,1,64),(1,4,2,7,17,64),(2,4,1,17,31,128),(1,2,2,31,7,128),(1,2,1,65,67,128),(1,1,1,1,8192,128),(1,1,1,257,1000,64)):
            for causal in (False,True):
                for variable in (False,True):
                    q=torch.randn((B,H,M,D),device='cuda',dtype=dtype)*.5;k=torch.randn((B,Hk,N,D),device='cuda',dtype=dtype)*.5;v=torch.randn_like(k);out=torch.empty(q.shape,device='cuda')
                    ql=torch.tensor([max(0,M-i-2) if variable else M for i in range(B)],device='cuda',dtype=torch.int32);kl=torch.tensor([max(0,N-i-3) if variable else N for i in range(B)],device='cuda',dtype=torch.int32)
                    want=reference(q,k,v,ql,kl,causal);a=Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),ql.data_ptr(),kl.data_ptr(),B,H,Hk,M,N,D,int(causal),D**-.5)
                    def call():
                        rc=fn(1 if dtype==torch.float16 else 2,a,torch.cuda.current_stream().cuda_stream)
                        if rc:raise RuntimeError(rc)
                    call();torch.cuda.synchronize();torch.testing.assert_close(out,want,rtol=.015 if dtype==torch.bfloat16 else .003,atol=.004 if dtype==torch.bfloat16 else .0006)
                    repeated=out.clone();call();torch.cuda.synchronize();assert torch.equal(out,repeated)
                    records.append({'dtype':str(dtype),'B':B,'H':H,'Hk':Hk,'M':M,'N':N,'D':D,'causal':causal,'varlen':variable,'max_abs':float((out-want).abs().max()),**measure(call),'status':'PASS'})
        print(dtype,'REGISTER_P_PASS',flush=True)
    (RESULTS/f'{args.stage}-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('REGISTER_P_MMA_PASS',args.stage,len(records))
if __name__=='__main__':main()
