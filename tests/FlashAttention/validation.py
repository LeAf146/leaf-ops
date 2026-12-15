# 提供 attention 的动态库调用、变长与因果掩码参考、正确性验证和计时工具。
import ctypes,json,argparse
from pathlib import Path
import torch
TEST_ROOT=Path(__file__).resolve().parent
ROOT=TEST_ROOT.parents[1]/'FlashAttention'
RESULTS=TEST_ROOT/'results'
RESULTS.mkdir(parents=True,exist_ok=True)

def load(stage):
    lib=ctypes.CDLL(str(ROOT/stage/'operator.so'));fn=lib.run_attention;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*6+[ctypes.c_int]*7+[ctypes.c_void_p]*3;fn.restype=ctypes.c_int;return lib,fn

def invoke(fn,q,k,v,out,ql,kl,causal,s,p):
    B,H,M,D=q.shape;Hk=k.shape[1];N=k.shape[2]
    return fn((torch.float32,torch.float16,torch.bfloat16).index(q.dtype),q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),ql.data_ptr(),kl.data_ptr(),B,H,Hk,M,N,D,int(causal),s.data_ptr(),p.data_ptr(),torch.cuda.current_stream().cuda_stream)

def reference(q,k,v,ql,kl,causal):
    B,H,M,D=q.shape;N=k.shape[2];groups=H//k.shape[1];kk=k.repeat_interleave(groups,1).double();vv=v.repeat_interleave(groups,1).double();scores=(q.double()@kk.transpose(-1,-2))/(D**.5)
    qi=torch.arange(M,device=q.device)[None,None,:,None];ki=torch.arange(N,device=q.device)[None,None,None,:];ok=(qi<ql[:,None,None,None])&(ki<kl[:,None,None,None])
    if causal:ok=ok&(ki<=qi+kl[:,None,None,None]-ql[:,None,None,None])
    scores=scores.masked_fill(~ok,-float('inf'));prob=torch.nan_to_num(scores.softmax(-1),nan=0.);return (prob@vv).float()

def measure(call):
    call();torch.cuda.synchronize();g=torch.cuda.CUDAGraph();a=torch.cuda.Event(enable_timing=True,external=True);b=torch.cuda.Event(enable_timing=True,external=True)
    with torch.cuda.graph(g):a.record();call();b.record()
    times=[]
    for i in range(15):
        g.replay();b.synchronize()
        if i>=5:times.append(a.elapsed_time(b))
    return {'median_ms':float(torch.tensor(times).median()),'samples_ms':times}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',default='all');parser.add_argument('--bench',action='store_true');args=parser.parse_args();torch.manual_seed(146)
    stages=['step0_materialized','step1_shared_allkv','step2_online','step3_async_double','step4_nonmatmul'] if args.stage=='all' else [args.stage]
    for stage in stages:
        lib,fn=load(stage);rows=[];bench=[]
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for B,H,Hk,M,N,D in ((1,1,1,1,1,32),(1,4,2,7,17,64),(2,4,1,17,31,128),(2,2,2,31,7,64),(1,2,1,1,64,128),(1,1,1,7,31,256)):
                for causal in (False,True):
                    for variable in (False,True):
                        q=torch.randn((B,H,M,D),device='cuda',dtype=dtype)*.5;k=torch.randn((B,Hk,N,D),device='cuda',dtype=dtype)*.5;v=torch.randn_like(k)
                        ql=torch.tensor([max(0,M-b-2) if variable else M for b in range(B)],device='cuda',dtype=torch.int32);kl=torch.tensor([max(0,N-b-3) if variable else N for b in range(B)],device='cuda',dtype=torch.int32)
                        out=torch.empty((B,H,M,D),device='cuda');s=torch.empty((B,H,M,N),device='cuda');p=torch.empty_like(s);want=reference(q,k,v,ql,kl,causal)
                        rc=invoke(fn,q,k,v,out,ql,kl,causal,s,p)
                        if rc==-2:
                            rows.append({'dtype':str(dtype),'B':B,'H':H,'Hk':Hk,'M':M,'N':N,'D':D,'status':'UNSUPPORTED_SHARED_CAPACITY'});continue
                        assert rc==0,(stage,rc);torch.cuda.synchronize();torch.testing.assert_close(out,want,rtol=1e-4,atol=1e-5)
                        before=out.clone();assert invoke(fn,q,k,v,out,ql,kl,causal,s,p)==0;torch.cuda.synchronize();assert torch.equal(out,before)
                        rows.append({'dtype':str(dtype),'B':B,'H':H,'Hk':Hk,'M':M,'N':N,'D':D,'causal':causal,'variable':variable,'max_abs':float((out-want).abs().max()),'status':'PASS'})
        print(stage,'ATTENTION_PASS',len(rows),flush=True)
        if args.bench:
            for dtype in (torch.float16,torch.bfloat16):
                for M,N in ((1,128),(32,128),(128,128),(256,256),(1000,1000)):
                    if stage=='step1_shared_allkv' and N>128:continue
                    B,H,Hk,D=1,2,1,64;q=torch.randn((B,H,M,D),device='cuda',dtype=dtype);k=torch.randn((B,Hk,N,D),device='cuda',dtype=dtype);v=torch.randn_like(k);out=torch.empty((B,H,M,D),device='cuda');ql=torch.full((B,),M,device='cuda',dtype=torch.int32);kl=torch.full((B,),N,device='cuda',dtype=torch.int32);s=torch.empty((B,H,M,N),device='cuda');p=torch.empty_like(s)
                    def call():
                        rc=invoke(fn,q,k,v,out,ql,kl,True,s,p)
                        if rc:raise RuntimeError(rc)
                    bench.append({'dtype':str(dtype),'M':M,'N':N,'D':D,**measure(call)})
        result=RESULTS;result.mkdir(exist_ok=True);(result/f'{stage}-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
        if bench:(result/f'{stage}-timings.json').write_text(json.dumps(bench,indent=2)+'\n')
if __name__=='__main__':main()
