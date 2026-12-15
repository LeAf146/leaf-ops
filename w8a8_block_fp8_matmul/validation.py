import ctypes,json,argparse
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
STAGES=['step00_dequant_bf16','step01_fp8_tensor','step02_token_channel','step03_block_promotion','step04_persistent','step05_l2_swizzle','step09_async_pipeline']
def load(stage):
    lib=ctypes.CDLL(str(ROOT/stage/'build/libgemm.so'));fn=lib.run_gemm
    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*9+[ctypes.c_void_p,ctypes.c_int]+[ctypes.c_void_p]*5;fn.restype=ctypes.c_int
    lib.create_blas.argtypes=[ctypes.POINTER(ctypes.c_void_p)];lib.create_blas.restype=ctypes.c_int;lib.destroy_blas.argtypes=[ctypes.c_void_p];lib.destroy_blas.restype=ctypes.c_int
    return lib,fn

def prepare(m,n,k,mode,dtype,pow2=True):
    kp=(k+127)//128*128;np=(n+127)//128*128;ald=(m+3)//4*4;bld=((n+127)//128+3)//4*4;groups=kp//128
    a=torch.zeros((m,kp),device='cuda',dtype=torch.float8_e4m3fn);b=torch.zeros((np,kp),device='cuda',dtype=a.dtype)
    if m and k:a[:,:k]=torch.randn((m,k),device='cuda').to(a.dtype)
    if n and k:b[:n,:k]=torch.randn((n,k),device='cuda').to(b.dtype)
    ashape=(1,) if mode==0 else (m,) if mode==1 else (groups,ald);bshape=(1,) if mode==0 else (np,) if mode==1 else (groups,bld)
    def scales(shape):
        x=torch.randint(-3,2,shape,device='cuda').float().exp2()
        return x if pow2 else x*torch.rand(shape,device='cuda').add(.25)
    sa=scales(ashape);sb=scales(bshape);out=torch.empty((m,n),device='cuda',dtype=dtype);da=torch.empty((m,kp),device='cuda',dtype=torch.bfloat16);db=torch.empty((np,kp),device='cuda',dtype=torch.bfloat16)
    return dict(a=a,b=b,sa=sa,sb=sb,out=out,da=da,db=db,dc=torch.empty((m,n),device='cuda'),m=m,n=n,k=k,kp=kp,np=np,ald=ald,bld=bld,mode=mode,dtype=dtype)

def reference(x,baseline=False,with_bound=False):
    m,n,kp=x['m'],x['n'],x['kp'];aa=x['a'].double();bb=x['b'][:n].double();mode=x['mode']
    if mode==0:aa*=x['sa'].double();bb*=x['sb'].double()
    elif mode==1:aa*=x['sa'][:,None].double();bb*=x['sb'][:n,None].double()
    else:
        aa*=x['sa'][:,:m].t().repeat_interleave(128,1).double();bb*=x['sb'][:,:((n+127)//128)].t().repeat_interleave(128,0)[:n].repeat_interleave(128,1).double()
    if baseline:aa=aa.to(torch.bfloat16).double();bb=bb.to(torch.bfloat16).double()
    result=aa@bb.t()
    return (result,aa.abs()@bb.abs().t()) if with_bound else result

def invoke(fn,x,handle,bias=None,act=0):
    return fn(x['a'].data_ptr(),x['b'].data_ptr(),x['sa'].data_ptr(),x['sb'].data_ptr(),x['out'].data_ptr(),*[x[k] for k in ('m','n','k','kp','np','ald','bld','mode')],int(x['dtype']==torch.float16),bias.data_ptr() if bias is not None else None,act,x['da'].data_ptr(),x['db'].data_ptr(),x['dc'].data_ptr(),handle,torch.cuda.current_stream().cuda_stream)

def timing(call):
    call();torch.cuda.synchronize();g=torch.cuda.CUDAGraph();a=torch.cuda.Event(enable_timing=True,external=True);b=torch.cuda.Event(enable_timing=True,external=True)
    with torch.cuda.graph(g):a.record();call();b.record()
    values=[]
    for i in range(15):
        g.replay();b.synchronize()
        if i>=5:values.append(a.elapsed_time(b))
    return {'median_ms':float(torch.tensor(values).median()),'samples_ms':values}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',default='all');args=parser.parse_args();torch.manual_seed(167)
    for stage in STAGES if args.stage=='all' else [args.stage]:
        variant=STAGES.index(stage);modes=(0,1,2) if variant==0 else (0,) if variant==1 else (1,) if variant==2 else (2,)
        lib,fn=load(stage);handle=ctypes.c_void_p();assert lib.create_blas(ctypes.byref(handle))==0;rows=[]
        for dtype in (torch.bfloat16,torch.float16):
            for mode in modes:
                for m,n,k in ((1,1,1),(7,17,33),(17,31,127),(33,129,129),(8,576,257),(129,255,384),(0,17,128),(7,0,128),(3,7,0)):
                    x=prepare(m,n,k,mode,dtype);unrounded,bound=reference(x,baseline=variant==0,with_bound=True);want=unrounded.to(dtype)
                    rc=invoke(fn,x,handle);assert rc==0,(stage,m,n,k,rc);torch.cuda.synchronize()
                    err=(x['out'].double()-unrounded).abs();strict=(x['out'].float()-want.float()).abs()>(.01 if dtype==torch.bfloat16 else .002)+(.016 if dtype==torch.bfloat16 else .003)*want.float().abs()
                    if m*n:
                        normalized=float((x['out'].double()-unrounded).norm()/unrounded.norm().clamp_min(1e-12));assert normalized<.006,(stage,m,n,k,normalized)
                        allowance=(2**(-8 if dtype==torch.bfloat16 else -11)+.001)*bound+1e-6
                        assert bool((err<=allowance).all()),(stage,m,n,k,float((err-allowance).max()))
                    else:normalized=0
                    saved=x['out'].clone();assert invoke(fn,x,handle)==0;torch.cuda.synchronize();assert torch.equal(saved,x['out'])
                    rows.append({'stage':stage,'dtype':str(dtype),'mode':mode,'M':m,'N':n,'K':k,'max_abs':float(err.max()) if m*n else 0,'normL2':normalized,'strict_element_mismatches':int(strict.sum()),'max_abs_over_sum_products':float((err/bound.clamp_min(1e-12)).max()) if m*n else 0,'status':'PASS'})
        assert lib.destroy_blas(handle)==0;(ROOT/'results').mkdir(exist_ok=True);(ROOT/f'results/{stage}-validation.json').write_text(json.dumps(rows,indent=2)+'\n');print(stage,'GEMM_PASS',len(rows),flush=True)
if __name__=='__main__':main()
