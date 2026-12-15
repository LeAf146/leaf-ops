# 对照 PyTorch 自动求导验证 attention 反向各阶段，并记录耗时与确定性。
import ctypes,json,argparse
import torch
from validate_partial_exp import Args
from validation import ROOT,RESULTS,measure,reference

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',default='all');args=p.parse_args()
    if args.stage=='step8d_cluster_pairkeys' and torch.cuda.get_device_capability()[0]!=10:
        print('CLUSTER_BACKWARD_NOT_EXECUTED: requires SM100');return
    torch.manual_seed(146);records=[]
    for stage in (('step8a_backward_atomic','step8b_backward_pairkeys','step8c_backward_deterministic') if args.stage=='all' else [args.stage]):
        lib=ctypes.CDLL(str(ROOT/stage/'operator.so'));fn=lib.attention_backward;fn.argtypes=[ctypes.c_int,Args]+[ctypes.c_void_p]*7;fn.restype=ctypes.c_int
        for dtype in (torch.float16,torch.bfloat16):
            for B,H,Hk,M,N,D in ((1,2,1,7,17,32),(2,4,2,17,31,64),(1,2,2,31,7,128)):
                for causal in (0,1):
                    q=torch.randn((B,H,M,D),device='cuda',dtype=dtype)*.5;k=torch.randn((B,Hk,N,D),device='cuda',dtype=dtype)*.5;v=torch.randn_like(k);ql=torch.full((B,),M,device='cuda',dtype=torch.int32);kl=torch.full((B,),N,device='cuda',dtype=torch.int32)
                    qd=q.double().requires_grad_();kd=k.double().requires_grad_();vd=v.double().requires_grad_();kk=kd.repeat_interleave(H//Hk,1);vv=vd.repeat_interleave(H//Hk,1);scores=qd@kk.transpose(-1,-2)/(D**.5)
                    if causal:scores=scores.masked_fill(torch.arange(N,device='cuda')[None,:]>torch.arange(M,device='cuda')[:,None]+N-M,-float('inf'))
                    pp=torch.nan_to_num(scores.softmax(-1),nan=0.);ref=pp@vv;go=torch.randn(ref.shape,device='cuda');ref.backward(go.double());prob=pp.detach().float().contiguous();out=ref.detach().float().contiguous();ds=torch.empty_like(prob);dq=torch.empty(q.shape,device='cuda');dk=torch.empty(k.shape,device='cuda');dv=torch.empty(v.shape,device='cuda')
                    a=Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),ql.data_ptr(),kl.data_ptr(),B,H,Hk,M,N,D,causal,D**-.5)
                    def call():
                        rc=fn(1 if dtype==torch.float16 else 2,a,prob.data_ptr(),go.data_ptr(),ds.data_ptr(),dq.data_ptr(),dk.data_ptr(),dv.data_ptr(),torch.cuda.current_stream().cuda_stream)
                        if rc:raise RuntimeError(rc)
                    call();torch.cuda.synchronize()
                    for got,want in ((dq,qd.grad),(dk,kd.grad),(dv,vd.grad)):torch.testing.assert_close(got,want.float(),rtol=.0002,atol=2e-5)
                    saved=[x.clone() for x in (dq,dk,dv)];call();torch.cuda.synchronize();exact=all(torch.equal(x,y) for x,y in zip((dq,dk,dv),saved))
                    if stage=='step8c_backward_deterministic':assert exact
                    records.append({'stage':stage,'dtype':str(dtype),'B':B,'H':H,'Hk':Hk,'M':M,'N':N,'D':D,'causal':causal,'repeated_bitexact':exact,**measure(call),'status':'PASS'})
        print(stage,'BACKWARD_PASS',flush=True)
    # Independent split-K two-CTA online softmax merge.
    lib=ctypes.CDLL(str(ROOT/'step7c_twocta_deterministic/operator.so'));fn=lib.split_attention;fn.argtypes=[ctypes.c_int,Args,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p];fn.restype=ctypes.c_int
    for M,N,D in ((1,1,32),(7,31,64),(31,7,128)):
        q=torch.randn((1,4,M,D),device='cuda',dtype=torch.float16);k=torch.randn((1,2,N,D),device='cuda',dtype=q.dtype);v=torch.randn_like(k);out=torch.empty(q.shape,device='cuda');ql=torch.tensor([M],device='cuda',dtype=torch.int32);kl=torch.tensor([N],device='cuda',dtype=torch.int32);a=Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),ql.data_ptr(),kl.data_ptr(),1,4,2,M,N,D,1,D**-.5);parts=torch.empty((1,4,M,2,D),device='cuda');stats=torch.empty((1,4,M,2,2),device='cuda');assert fn(1,a,parts.data_ptr(),stats.data_ptr(),torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize();torch.testing.assert_close(out,reference(q,k,v,ql,kl,True),rtol=1e-4,atol=1e-5)
    name='backward-validation' if args.stage=='all' else args.stage+'-validation'
    (RESULTS/f'{name}.json').write_text(json.dumps(records,indent=2)+'\n');print('BACKWARD_AND_SPLITK_PASS',len(records))
if __name__=='__main__':main()
