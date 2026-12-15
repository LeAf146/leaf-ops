import ctypes,json,argparse
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
class Params(ctypes.Structure):
    _fields_=[(key,ctypes.c_int) for key in ('T','Hq','Hk','D','R','stride','qoff','koff','voff','interleave','gemma','cache_type','paged','q_head_major','block_size','max_blocks','num_pages','grid_order','warps','cache_low_precision')]+[('eps',ctypes.c_float)]
class Args(ctypes.Structure):
    _fields_=[(key,ctypes.c_void_p) for key in ('input','qw','kw','cs','pos','seq','cache_pos','block_table','qo','ko','vo','scratch')]
def load(stage):
    lib=ctypes.CDLL(str(ROOT/stage/'operator.so'));fn=lib.qkr_run;fn.argtypes=[ctypes.c_int,Args,Params,ctypes.c_void_p];fn.restype=ctypes.c_int;return lib,fn

def case(m=3,hq=4,hk=2,d=128,r=None,dtype=torch.bfloat16,interleave=0,gemma=0,layout=0,padded=False,offset=0,low=False,paged=False,head_major=False,cache_type=0,warps=4,grid=0):
    r=d if r is None else r;qoff=0;koff=hq*d*(2 if layout else 1);voff=koff+hk*d;span=voff+hk*d;stride=span+(3 if padded else 0)
    raw=torch.randn(max(1,m*stride+offset),device='cuda',dtype=dtype)*.5;x=raw[offset:]
    qw=torch.randn(d,device='cuda',dtype=dtype)*.3+1;kw=torch.randn_like(qw)*.3+1
    pos=torch.arange(m,device='cuda',dtype=torch.int32)*3+2
    cs=torch.randn((m,r//2,2),device='cuda',dtype=dtype if low else torch.float32)*.2
    if r:cs[:,:,0]+=1
    seq=torch.arange(m,device='cuda',dtype=torch.int32)%2;cp=torch.div(torch.arange(m,device='cuda',dtype=torch.int32),2,rounding_mode='floor')
    block=4;maxblocks=max(1,(m+7)//8);pages=maxblocks*2
    table=torch.randperm(pages,device='cuda',dtype=torch.int64).int().reshape(2,maxblocks)
    q=torch.full((hq,m,d) if head_major else (m,hq,d),42.,device='cuda',dtype=dtype)
    cache_dtype=torch.float8_e4m3fn if cache_type==2 else torch.float16 if cache_type==1 else dtype
    k=torch.full((pages,block,hk,d) if paged else (m,hk,d),16.,device='cuda',dtype=cache_dtype);v=torch.full_like(k,16.)
    scratch=torch.empty(max(1,m*(hq+2*hk)*d),device='cuda',dtype=dtype)
    p=Params(m,hq,hk,d,r,stride,qoff,koff,voff,interleave,gemma,cache_type,int(paged),int(head_major),block,maxblocks,pages,grid,warps,int(low),1e-6)
    tensors={'input':x,'qw':qw,'kw':kw,'cs':cs,'pos':pos,'seq':seq,'cache_pos':cp,'block_table':table,'qo':q,'ko':k,'vo':v,'scratch':scratch}
    a=Args(**{key:t.data_ptr() for key,t in tensors.items()})
    return a,p,tensors

def reference(p,t):
    x=t['input'].as_strided((p.T,p.stride),(p.stride,1));q=x[:,p.qoff:p.qoff+p.Hq*p.D].reshape(p.T,p.Hq,p.D);k=x[:,p.koff:p.koff+p.Hk*p.D].reshape(p.T,p.Hk,p.D);v=x[:,p.voff:p.voff+p.Hk*p.D].reshape(p.T,p.Hk,p.D)
    outs=[]
    for a,w in ((q,t['qw']),(k,t['kw'])):
        n=(a.double()*torch.rsqrt(a.double().square().mean(-1,keepdim=True)+p.eps)*(w.double()+p.gemma)).to(a.dtype)
        o=n.clone();rr=p.R
        if rr:
            j=torch.arange(rr,device='cuda');pair=j//2 if p.interleave else j%(rr//2);partner=j^1 if p.interleave else torch.where(j<rr//2,j+rr//2,j-rr//2)
            sign=torch.where((j%2==0) if p.interleave else (j<rr//2),-1.,1.)
            cs=t['cs'].float();own=n[:,:,:rr].float()*cs[:,None,pair,0];other=n[:,:,partner].float()*cs[:,None,pair,1]
            if p.cache_low_precision:own=own.to(n.dtype).float();other=other.to(n.dtype).float()
            o[:,:,:rr]=(own+sign*other).to(n.dtype)
        outs.append(o)
    return outs[0],outs[1],v

def invoke(fn,a,p,dtype):return fn(int(dtype==torch.bfloat16),a,p,torch.cuda.current_stream().cuda_stream)
def check(fn,a,p,t,dtype):
    q,k,v=reference(p,t);rc=invoke(fn,a,p,dtype);assert rc==0,rc;torch.cuda.synchronize()
    gotq=t['qo'].transpose(0,1) if p.q_head_major else t['qo']
    torch.testing.assert_close(gotq,q,rtol=.02 if dtype==torch.bfloat16 else .003,atol=.002)
    if p.paged:
        indices=t['block_table'][t['seq'].long(),(t['cache_pos']//p.block_size).long()];slots=t['cache_pos']%p.block_size
        gotk=t['ko'][indices,slots];gotv=t['vo'][indices,slots]
    else:gotk=t['ko'];gotv=t['vo']
    torch.testing.assert_close(gotk.float(),k.to(gotk.dtype).float(),rtol=.02 if dtype==torch.bfloat16 else .003,atol=.002)
    assert torch.equal(gotv.float(),v.to(gotv.dtype).float())
    return {'q_abs':float((gotq.float()-q.float()).abs().max()) if p.T else 0,'k_abs':float((gotk.float()-k.to(gotk.dtype).float()).abs().max()) if p.T else 0}

def timing(fn,a,p,dtype):
    invoke(fn,a,p,dtype);torch.cuda.synchronize();g=torch.cuda.CUDAGraph();start=torch.cuda.Event(enable_timing=True,external=True);end=torch.cuda.Event(enable_timing=True,external=True)
    with torch.cuda.graph(g):start.record();invoke(fn,a,p,dtype);end.record()
    times=[]
    for i in range(25):
        g.replay();end.synchronize()
        if i>=5:times.append(start.elapsed_time(end))
    return {'median_ms':float(torch.tensor(times).median()),'samples_ms':times}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',default='all');parser.add_argument('--bench',action='store_true');args=parser.parse_args();torch.manual_seed(146)
    stages=[p.parent.name for p in sorted(ROOT.glob('step[0-7]*/operator.so'))] if args.stage=='all' else [args.stage]
    for stage in stages:
        lib,fn=load(stage);records=[];bench=[]
        for dtype in (torch.float16,torch.bfloat16):
            for d in (64,128,256):
                for interleave in (0,1):
                    for low in (False,True):
                        for rot in (0,d//2,d):
                            for layout,padded,offset in ((0,False,0),(1,True,1)):
                                a,p,t=case(d=d,r=rot,dtype=dtype,interleave=interleave,low=low,layout=layout,padded=padded,offset=offset,gemma=layout)
                                error=check(fn,a,p,t,dtype);records.append({'dtype':str(dtype),'d':d,'r':rot,'interleave':interleave,'low':low,'layout':layout,**error,'status':'PASS'})
            for cache_type in (0,1,2):
                a,p,t=case(m=13,dtype=dtype,paged=True,head_major=True,cache_type=cache_type);check(fn,a,p,t,dtype)
            a,p,t=case(m=0,dtype=dtype);assert invoke(fn,a,p,dtype)==0
        print(stage,'CORRECTNESS_PASS',len(records),flush=True)
        if args.bench:
            for dtype in (torch.float16,torch.bfloat16):
                for m in (1,8,64,128,512,4096,16384):
                    a,p,t=case(m=m,hq=32,hk=8,dtype=dtype)
                    bench.append({'dtype':str(dtype),'m':m,'hq':32,'hk':8,'d':128,**timing(fn,a,p,dtype)})
        out=ROOT/'results';out.mkdir(exist_ok=True);(out/f'{stage}-validation.json').write_text(json.dumps(records,indent=2)+'\n')
        if bench:(out/f'{stage}-timings.json').write_text(json.dumps(bench,indent=2)+'\n')
if __name__=='__main__':main()
