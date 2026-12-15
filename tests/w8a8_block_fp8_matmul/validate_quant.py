# 验证 FP8 量化模式、缩放因子、随机舍入、Hadamard 变换及 E8M0 转换。
import ctypes,json
import torch
from validation import ROOT,RESULTS,timing

def load():
    lib=ctypes.CDLL(str(ROOT/'step06_quant_precision/build/operator.so'));q=lib.quantize_matrix;q.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_int]*8+[ctypes.c_uint,ctypes.c_void_p];q.restype=ctypes.c_int
    h=lib.hadamard_matrix;h.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*2+[ctypes.c_int]*3+[ctypes.c_void_p];h.restype=ctypes.c_int
    up=lib.e8m0_to_float;up.argtypes=[ctypes.c_void_p]*2+[ctypes.c_int,ctypes.c_void_p];up.restype=ctypes.c_int
    return lib,q,h,up

def quantize(q,x,mode,is_b=0,pow2=0,stochastic=0,seed=137):
    rows,k=x.shape;kp=(k+127)//128*128;ld=((rows+127)//128+3)//4*4 if is_b else (rows+3)//4*4
    shape=(1,) if mode==0 else (rows,) if mode==1 else (kp//128,ld)
    values=torch.zeros((rows,kp),device='cuda',dtype=torch.float8_e4m3fn);scales=torch.zeros(shape,device='cuda');e8=torch.zeros(shape,device='cuda',dtype=torch.uint8)
    def call():
        rc=q(int(x.dtype==torch.float16),x.data_ptr(),values.data_ptr(),scales.data_ptr(),e8.data_ptr(),rows,k,kp,ld,mode,is_b,pow2,stochastic,seed,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
    call();torch.cuda.synchronize()
    if mode==0:s=scales
    elif mode==1:s=scales[:,None]
    elif is_b:s=scales[:,:((rows+127)//128)].t().repeat_interleave(128,0)[:rows].repeat_interleave(128,1)
    else:s=scales[:,:rows].t().repeat_interleave(128,1)
    return values,scales,e8,values.float()*s,call

def hash32(x):
    x^=x>>16;x=x*0x7feb352d&0xffffffff;x^=x>>15;x=x*0x846ca68b&0xffffffff;return x^(x>>16)
def rotate_reference(x):
    padded=torch.nn.functional.pad(x.float(),(0,(-x.shape[1])%128));r=padded.reshape(x.shape[0],-1,128)
    signs=torch.tensor([1 if hash32(i+12345)&1 else -1 for i in range(128)],device='cuda');r=r*signs
    width=1
    while width<128:
        t=r.reshape(x.shape[0],-1,width*2);a=t[...,:width].clone();b=t[...,width:].clone();r=torch.cat((a+b,a-b),-1).reshape_as(r);width*=2
    return r.reshape_as(padded)/(128**.5)

def main():
    torch.manual_seed(137);lib,q,h,up=load();records=[]
    for dtype in (torch.bfloat16,torch.float16):
        for rows,k in ((1,1),(7,127),(17,129),(129,257),(1,8192)):
            x=torch.randn((rows,k),device='cuda',dtype=dtype)
            for mode in (0,1,2):
                for is_b in (0,1):
                    for pow2 in (0,1):
                        val,scale,e8,got,call=quantize(q,x,mode,is_b,pow2)
                        kp=got.shape[1];padded=torch.nn.functional.pad(x.float(),(0,kp-k))
                        if mode==0:want_scale=(padded.abs().max()/448).clamp_min(1e-12);s=want_scale
                        elif mode==1:want_scale=(padded.abs().amax(-1)/448).clamp_min(1e-12);s=want_scale[:,None]
                        else:
                            xp=torch.nn.functional.pad(padded,(0,0,0,(-rows)%128)) if is_b else padded
                            blocks=xp.reshape(-1,128,kp//128,128) if is_b else xp.reshape(rows,kp//128,128)
                            want_scale=(blocks.abs().amax((1,3)) if is_b else blocks.abs().amax(-1))/448;want_scale=want_scale.clamp_min(1e-12)
                            s=want_scale.repeat_interleave(128,0)[:rows].repeat_interleave(128,1) if is_b else want_scale.repeat_interleave(128,1)
                        if pow2:want_scale=want_scale.log2().ceil().exp2();s=s.log2().ceil().exp2()
                        stored=scale if mode!=2 else scale[:,:want_scale.shape[0]].t()
                        torch.testing.assert_close(stored.reshape(-1),want_scale.reshape(-1),rtol=1e-6,atol=1e-10)
                        wanted=(padded/s).to(torch.float8_e4m3fn).float()*s;diff=(got-wanted).abs();assert float((diff/(s+1e-30)).max())<=32
                        cos=float(torch.nn.functional.cosine_similarity(got.reshape(1,-1),padded.reshape(1,-1)));assert cos>=.999,(dtype,rows,k,mode,is_b,pow2,cos)
                        if pow2:
                            expanded=torch.empty_like(scale);assert up(e8.data_ptr(),expanded.data_ptr(),e8.numel(),torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize();mask=scale!=0;assert torch.equal(expanded[mask],scale[mask])
                        records.append({'kind':'quant','dtype':str(dtype),'rows':rows,'K':k,'mode':mode,'is_b':is_b,'pow2':pow2,'cosine':cos,**timing(call),'status':'PASS'})
            kp=(k+127)//128*128;out=torch.empty((rows,kp),device='cuda',dtype=dtype)
            def rotated():
                rc=h(int(dtype==torch.float16),x.data_ptr(),out.data_ptr(),rows,k,kp,torch.cuda.current_stream().cuda_stream)
                if rc:raise RuntimeError(rc)
            rotated();torch.cuda.synchronize();wanted=rotate_reference(x).to(dtype);torch.testing.assert_close(out,wanted,rtol=.004,atol=.002)
            records.append({'kind':'rotation','dtype':str(dtype),'rows':rows,'K':k,**timing(rotated),'status':'PASS'})
    # Expected-value stochastic check, with maximum448 forcing quant scale1.
    x=torch.full((4096,128),1.0625,device='cuda',dtype=torch.bfloat16);x[:,-1]=448
    v,s,_,decoded,_=quantize(q,x,1,stochastic=1,seed=41);saved=v.view(torch.uint8).clone();v2,_,_,_,_=quantize(q,x,1,stochastic=1,seed=41);assert torch.equal(saved,v2.view(torch.uint8));v3,_,_,_,_=quantize(q,x,1,stochastic=1,seed=42);assert int((saved!=v3.view(torch.uint8)).sum())>1000
    mean=float(decoded[:,:-1].mean());assert abs(mean-1.0625)<.001
    records.append({'kind':'stochastic_expectation','target':1.0625,'mean':mean,'fixed_seed_bitexact':True,'status':'PASS'})
    # Pairing the SAME transform on rows of A and rows of B preserves A*B^T.
    for k in (128,257,1024):
        a=torch.randn((17,k),device='cuda',dtype=torch.bfloat16);b=torch.randn((31,k),device='cuda',dtype=a.dtype);kp=(k+127)//128*128;ar=torch.empty((17,kp),device='cuda',dtype=a.dtype);br=torch.empty((31,kp),device='cuda',dtype=a.dtype)
        assert h(0,a.data_ptr(),ar.data_ptr(),17,k,kp,torch.cuda.current_stream().cuda_stream)==0;assert h(0,b.data_ptr(),br.data_ptr(),31,k,kp,torch.cuda.current_stream().cuda_stream)==0
        want=a.float()@b.float().t();rot=ar.float()@br.float().t();cos=float(torch.nn.functional.cosine_similarity(rot.reshape(1,-1),want.reshape(1,-1)));assert cos>.9999
        qa,_,_,ad,_=quantize(q,ar,2);qb,_,_,bd,_=quantize(q,br,2,is_b=1);got=ad@bd.t();qc=float(torch.nn.functional.cosine_similarity(got.reshape(1,-1),want.reshape(1,-1)));assert qc>=.999
        records.append({'kind':'paired_gemm','K':k,'rotation_cosine':cos,'quantized_cosine':qc,'status':'PASS'})
    (RESULTS/'quant-precision-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('QUANT_PRECISION_PASS',len(records))
if __name__=='__main__':main()
