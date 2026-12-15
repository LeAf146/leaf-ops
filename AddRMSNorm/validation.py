"""Independent double-precision reference, strides/alignment and event timing."""
import argparse
import ctypes
import csv
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent

def load(stage):
    lib = ctypes.CDLL(str(ROOT / stage / 'librms.so'))
    fn = lib.rms_run
    fn.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*5 + [ctypes.c_float] + [ctypes.c_int]*4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return lib, fn

def invoke(fn, x, r, w, scratch, variant=0, policy=0, gemma=False, eps=1e-6):
    return fn(x.data_ptr(), r.data_ptr(), w.data_ptr(), scratch.data_ptr(), x.shape[0], x.shape[1], x.stride(0), r.stride(0), x.stride(0), eps, int(x.dtype==torch.float16), variant, policy, int(gemma), torch.cuda.current_stream().cuda_stream)

def inputs(m,h,dtype,strided=False,offset=0):
    xs=h+3 if strided else h
    rs=h+5 if strided else h
    xbase=torch.empty(max(1,m*xs+offset),device='cuda',dtype=dtype)
    rbase=torch.empty(max(1,m*rs+offset),device='cuda',dtype=dtype)
    x=xbase[offset:].as_strided((m,h),(xs,1))
    r=rbase[offset:].as_strided((m,h),(rs,1))
    x.normal_(0,0.5);r.normal_(0,0.5)
    w=torch.randn(h+offset,device='cuda',dtype=dtype)[offset:]
    return x,r,w,torch.empty(max(m,1),device='cuda',dtype=torch.float32)

def reference(x,r,w,gemma=False):
    rr=(x.double()+r.double()).to(x.dtype)
    inv=torch.rsqrt(rr.double().square().mean(-1,keepdim=True)+1e-6)
    return (rr.double()*inv*(w.double()+int(gemma))).to(x.dtype),rr

def check_case(fn,m,h,dtype,strided=False,offset=0,gemma=False,policy=0,variant=0):
    x,r,w,s=inputs(m,h,dtype,strided,offset)
    want,rr=reference(x,r,w,gemma)
    rc=invoke(fn,x,r,w,s,variant,policy,gemma)
    if rc: raise RuntimeError(f'CUDA return={rc}')
    torch.cuda.synchronize()
    assert torch.equal(r,rr),'residual differs'
    # The final low precision rounding can differ one ULP at tie boundaries.
    torch.testing.assert_close(x,want,rtol=0.009 if dtype==torch.bfloat16 else 0.0015,atol=2e-6)
    if m:
        ordered=lambda z: torch.where((z.view(torch.int16).int()&65535)>=32768,-((z.view(torch.int16).int()&65535)-32768),z.view(torch.int16).int()&65535)
        max_ulp=int((ordered(x.contiguous())-ordered(want.contiguous())).abs().max())
        assert max_ulp<=2, f'norm ULP={max_ulp}'
    return float((x.float()-want.float()).abs().max()) if m else 0.

def benchmark(fn,m,h,dtype,variant=0,policy=0):
    x,r,w,s=inputs(m,h,dtype)
    x0=x.clone();r0=r.clone()
    # Record events inside the captured GPU graph: host Python launch latency is
    # excluded and pristine-input restoration is outside the event interval.
    assert invoke(fn,x,r,w,s,variant,policy)==0
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    a=torch.cuda.Event(enable_timing=True,external=True);b=torch.cuda.Event(enable_timing=True,external=True)
    with torch.cuda.graph(graph):
        x.copy_(x0);r.copy_(r0)
        a.record();rc=invoke(fn,x,r,w,s,variant,policy);b.record()
    if rc:raise RuntimeError(rc)
    durations=[]
    for it in range(25):
        graph.replay();b.synchronize()
        if it>=5:durations.append(a.elapsed_time(b))
    times=torch.tensor(durations)
    return {'median_ms':float(times.median()),'min_ms':min(durations),'max_ms':max(durations),'samples_ms':json.dumps(durations)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',default='all');p.add_argument('--bench',action='store_true');p.add_argument('--full',action='store_true');a=p.parse_args()
    torch.manual_seed(146)
    stages=[p.parent.name for p in sorted(ROOT.glob('step*/librms.so')) if p.parent.name.startswith(('step0','step1','step2','step3','step4'))] if a.stage=='all' else [a.stage]
    results=[];bench=[]
    for stage in stages:
        lib,fn=load(stage)
        cases=[(1,1),(7,7),(3,127),(5,129),(8,2048),(32,4096),(17,7168),(3,16384)]
        for dtype in (torch.bfloat16,torch.float16):
            for m,h in cases:
                for strided,offset in ((False,0),(False,1),(True,0)):
                    err=check_case(fn,m,h,dtype,strided,offset)
                    results.append(dict(stage=stage,m=m,h=h,dtype=str(dtype),strided=strided,offset=offset,max_abs_err=err,status='PASS'))
            check_case(fn,3,2048,dtype,gemma=True)
            check_case(fn,0,129,dtype)
            x,r,w,s=inputs(2,128,dtype)
            assert invoke(fn,x,x,w,s)==1,'alias must be rejected'
        # The fixed policy retains exactly the same row reduction order for all batch sizes.
        for m in (1,32,257):
            x,r,w,s=inputs(m,2048,torch.bfloat16)
            x[:]=x[0].clone();r[:]=r[0].clone()
            assert invoke(fn,x,r,w,s,policy=1)==0
            torch.cuda.synchronize()
            assert torch.equal(x,x[0].expand_as(x))
        print(stage,'CORRECTNESS_PASS',flush=True)
        if a.bench:
            for dtype in (torch.bfloat16,torch.float16):
                for m in ([1,32,1024,8192,65536] if a.full else [1,1024,8192]):
                    for h in ([2048,4096,7168] if a.full else [4096]):
                        check_case(fn,m,h,dtype)
                        row={'stage':stage,'m':m,'h':h,'dtype':str(dtype),**benchmark(fn,m,h,dtype)}
                        bench.append(row);print(stage,m,h,str(dtype),row['median_ms'],flush=True)
    out=ROOT/'results';out.mkdir(exist_ok=True)
    name='all' if a.stage=='all' else a.stage
    (out/f'{name}-correctness.json').write_text(json.dumps(results,indent=2)+'\n')
    if bench:
        with (out/f'{name}-timings.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(bench[0]));writer.writeheader();writer.writerows(bench)
    print('VALIDATION_PASS',len(results),'cases',flush=True)

if __name__=='__main__':main()
