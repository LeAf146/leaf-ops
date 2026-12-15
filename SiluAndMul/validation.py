import argparse,ctypes,csv,json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent

def load(stage):
    lib=ctypes.CDLL(str(ROOT/stage/'libsilu.so'));fn=lib.launch
    fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*9+[ctypes.c_float]*4+[ctypes.c_int]+[ctypes.c_void_p]*2;fn.restype=ctypes.c_int
    return lib,fn

def run(fn,x,y,s,layout=0,act=0,exp_mode=0,narrow=1,alpha=1.702,beta=0.,limit=7.,linear_beta=1.,split=1,valid=None):
    return fn(x.data_ptr(),y.data_ptr(),s.data_ptr(),x.shape[0],y.shape[1],x.stride(0),y.stride(0),int(x.dtype==torch.float16),layout,act,exp_mode,narrow,alpha,beta,limit,linear_beta,split,valid.data_ptr() if valid is not None else None,torch.cuda.current_stream().cuda_stream)

def inputs(m,d,dtype,offset=0,padded=False):
    stride=2*d+3 if padded else 2*d;ostride=d+5 if padded else d
    xb=torch.empty(max(1,m*stride+offset),device='cuda',dtype=dtype);yb=torch.full((max(1,m*ostride+offset),),42.,device='cuda',dtype=dtype)
    x=xb[offset:].as_strided((m,2*d),(stride,1));y=yb[offset:].as_strided((m,d),(ostride,1));x.normal_(0,2)
    s=torch.empty((max(m,1),max(d,1)),device='cuda',dtype=dtype)
    return x,y,s

def reference(x,layout=0,act=0,narrow=1,alpha=1.702,beta=0.,limit=7.,linear_beta=1.):
    d=x.shape[1]//2
    g,u=(x[:,::2].double(),x[:,1::2].double()) if layout==2 else (x[:,:d].double(),x[:,d:].double()) if layout==0 else (x[:,d:].double(),x[:,:d].double())
    if act in (1,2):g=g.clamp_max(limit);u=u.clamp(-limit,limit)+beta
    if act==2:a=g*torch.sigmoid(alpha*g)
    elif act==3:a=beta*torch.tanh(g/beta)*torch.sigmoid(g);u=linear_beta*torch.tanh(u/linear_beta)
    elif act==4:a=.5*g*(1+torch.tanh(.7978845608028654*(g+.044715*g**3)))
    else:a=g*torch.sigmoid(g)
    if narrow:a=a.to(x.dtype).double()
    return (a*u).to(x.dtype)

def check(fn,m,d,dtype,offset=0,padded=False,layout=0,act=0,exp_mode=0,narrow=1,beta=0.,limit=7.,valid=None,split=1):
    x,y,s=inputs(m,d,dtype,offset,padded);want=reference(x,layout,act,narrow,beta=beta,limit=limit)
    rc=run(fn,x,y,s,layout,act,exp_mode,narrow,beta=beta,limit=limit,split=split,valid=valid)
    if rc:raise RuntimeError(rc)
    torch.cuda.synchronize()
    if valid is not None:
        mask=valid.bool();assert bool((y[~mask]==42).all());y=y[mask];want=want[mask]
    torch.testing.assert_close(y,want,rtol=.01 if dtype==torch.bfloat16 else .002,atol=.00002)
    if y.numel():
        codes=lambda a:a.contiguous().view(torch.int16).int()&65535
        ordered=lambda a:torch.where(codes(a)>=32768,-(codes(a)-32768),codes(a))
        ulp=int((ordered(y)-ordered(want)).abs().max())
        if ulp>2 and act!=4:
            delta=(y.float()-want.float()).abs();idx=int(delta.reshape(-1).argmax())
            raise AssertionError(f'ULP={ulp} dtype={dtype} act={act} exp={exp_mode} narrow={narrow} max_abs={float(delta.max())} got={float(y.reshape(-1)[idx])} want={float(want.reshape(-1)[idx])}')
    else:ulp=0
    return {'m':m,'d':d,'dtype':str(dtype),'offset':offset,'padded':padded,'layout':layout,'act':act,'exp':exp_mode,'narrow':narrow,'ulp':ulp,'status':'PASS'}

def timing(fn,m,d,dtype,split=1):
    x,y,s=inputs(m,d,dtype)
    run(fn,x,y,s,exp_mode=1,split=split);torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph();a=torch.cuda.Event(enable_timing=True,external=True);b=torch.cuda.Event(enable_timing=True,external=True)
    with torch.cuda.graph(g):a.record();run(fn,x,y,s,exp_mode=1,split=split);b.record()
    times=[]
    for i in range(25):
        g.replay();b.synchronize()
        if i>=5:times.append(a.elapsed_time(b))
    return {'median_ms':float(torch.tensor(times).median()),'samples_ms':times}

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',default='all');p.add_argument('--bench',action='store_true');a=p.parse_args()
    torch.manual_seed(146);records=[];bench=[]
    stages=[f.parent.name for f in sorted(ROOT.glob('step*/libsilu.so')) if f.parent.name in ('step00_two_kernel','step01_scalar_fused','step02_vector128','step03_row_alignment','step05_row_split')] if a.stage=='all' else [a.stage]
    for stage in stages:
        lib,fn=load(stage);restricted=stage=='step02_vector128';split=4 if stage=='step05_row_split' else 1
        for dtype in (torch.bfloat16,torch.float16):
            cases=[(1,8),(3,128),(7,2048),(32,4096),(8,7168)] if restricted else [(1,1),(3,7),(2,127),(7,129),(1,2048),(32,4096),(8,7168)]
            for m,d in cases:
                for offset,padded in ([(0,False)] if restricted else [(0,False),(1,False),(0,True)]):
                    for layout in (range(2) if restricted else range(3)):
                        records.append({'stage':stage,**check(fn,m,d,dtype,offset,padded,layout=layout,split=split)})
            for act in range(5):
                for exp_mode in range(3):
                    for narrow in ([1] if stage=='step00_two_kernel' else [0,1]):
                        records.append({'stage':stage,**check(fn,7,128,dtype,act=act,exp_mode=exp_mode,narrow=narrow,beta=1.5 if act==3 else 1.,split=split)})
            for limit in (0.,7.):check(fn,3,128,dtype,act=1,limit=limit,split=split)
            check(fn,0,128,dtype,split=split)
            valid=torch.tensor([1,0,1,0],device='cuda',dtype=torch.int32);check(fn,4,128,dtype,valid=valid,split=split)
        print(stage,'PASS',flush=True)
        if a.bench:
            for dtype in (torch.bfloat16,torch.float16):
                for m in (1,8,128,512,8192):
                    for d in (3584,7168,8192):
                        for spl in ([1,2,4,8] if stage=='step05_row_split' else [1]):
                            r={'stage':stage,'dtype':str(dtype),'m':m,'d':d,'split':spl,**timing(fn,m,d,dtype,spl)};bench.append(r)
        out=ROOT/'results';out.mkdir(exist_ok=True)
        (out/f'{stage}-correctness.json').write_text(json.dumps([r for r in records if r['stage']==stage],indent=2)+'\n')
        if bench:(out/f'{stage}-timings.json').write_text(json.dumps([r for r in bench if r['stage']==stage],indent=2)+'\n')
    print('SILU_VALIDATION_PASS',len(records),flush=True)
if __name__=='__main__':main()
