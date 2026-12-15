# 验证上游归一化、激活或 attention 与 FP8 量化融合的结果及后续 GEMM 接口兼容性。
import ctypes,json
import torch
from validation import ROOT,RESULTS,load as gemm_load,invoke,timing
from validate_quant import load as quant_load,quantize

def main():
    torch.manual_seed(137);lib=ctypes.CDLL(str(ROOT/'step08_upstream_fusions/build/operator.so'));fn=lib.fused_upstream_quant
    fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6+[ctypes.c_int]*4+[ctypes.c_float,ctypes.c_void_p];fn.restype=ctypes.c_int
    att=lib.fused_attention_quant;att.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5+[ctypes.c_int]*6+[ctypes.c_void_p];att.restype=ctypes.c_int
    qlib,q,_,_=quant_load();gl,gfn=gemm_load('step03_block_promotion');handle=ctypes.c_void_p();assert gl.create_blas(ctypes.byref(handle))==0;records=[]
    def gemmcheck(qout,scales,want,m,d,kp,ld):
        n=129;b=torch.randn((n,kp),device='cuda',dtype=want.dtype)*.2;qb,sb,_,db,_=quantize(q,b,2,is_b=1)
        # The exact MN-major scale buffer goes straight into the stage3 ABI.
        output=torch.empty((m,n),device='cuda',dtype=want.dtype);x=dict(a=qout,b=qb,sa=scales,sb=sb,out=output,da=output,db=output,dc=output,m=m,n=n,k=d,kp=kp,np=n,ald=ld,bld=sb.shape[1],mode=2,dtype=want.dtype)
        assert invoke(gfn,x,handle)==0;torch.cuda.synchronize();aa=qout.float()*scales[:,:m].t().repeat_interleave(128,1);ref=aa@db.t();cos=float(torch.nn.functional.cosine_similarity(output.float().reshape(1,-1),ref.reshape(1,-1)));assert cos>=.999
        return cos
    for dtype in (torch.bfloat16,torch.float16):
        for m,d in ((1,128),(7,257),(32,2048)):
            kp=(d+127)//128*128;ld=(m+3)//4*4;x=torch.randn((m,d),device='cuda',dtype=dtype)*.5;r0=torch.randn_like(x)*.5;r=r0.clone();gamma=torch.randn(d,device='cuda',dtype=dtype)*.1+1;gate=torch.randn_like(x);out=torch.empty((m,kp),device='cuda',dtype=torch.float8_e4m3fn);scales=torch.zeros((kp//128,ld),device='cuda')
            for kind in (0,1):
                if kind==0:
                    residual=(x.float()+r0.float()).to(dtype);normal=(residual.float()*torch.rsqrt(residual.float().square().mean(-1,keepdim=True)+1e-6)*gamma.float()).to(dtype)
                else:normal=(torch.nn.functional.silu(x.float())*gate.float()).to(dtype)
                def call():
                    # reset in-place residual before event in the graph
                    if kind==0:r.copy_(r0)
                    rc=fn(int(dtype==torch.float16),kind,x.data_ptr(),r.data_ptr() if kind==0 else None,gamma.data_ptr(),gate.data_ptr(),out.data_ptr(),scales.data_ptr(),m,d,kp,ld,1e-6,torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                call();torch.cuda.synchronize()
                if kind==0:assert torch.equal(r,residual)
                _,ws,_,want,_=quantize(q,normal,2);decoded=out.float()*scales[:,:m].t().repeat_interleave(128,1);cos=float(torch.nn.functional.cosine_similarity(decoded.reshape(1,-1),want.reshape(1,-1)));assert cos>=.999
                torch.testing.assert_close(scales[:,:m],ws[:,:m],rtol=.01,atol=1e-7)
                cg=gemmcheck(out,scales,normal,m,d,kp,ld)
                records.append({'kind':'AddRMSNorm' if kind==0 else 'SiLUAndMul','dtype':str(dtype),'M':m,'D':d,'cosine':cos,'gemm_cosine':cg,**timing(call),'timing_includes_residual_restore':kind==0,'status':'FUSED_GEMM_PASS'})
        for m,n,d in ((1,17,128),(7,31,128),(17,7,256)):
            kp=(d+127)//128*128;ld=(m+3)//4*4;qv=torch.randn((m,d),device='cuda',dtype=dtype)*.5;kv=torch.randn((n,d),device='cuda',dtype=dtype)*.5;vv=torch.randn_like(kv)
            for causal in (0,1):
                scores=qv.double()@kv.double().t()/(d**.5)
                if causal:scores.masked_fill_(torch.arange(n,device='cuda')[None,:]>torch.arange(m,device='cuda')[:,None]+n-m,-float('inf'))
                normal=(torch.nan_to_num(scores.softmax(-1),nan=0)@vv.double()).to(dtype);out=torch.empty((m,kp),device='cuda',dtype=torch.float8_e4m3fn);scales=torch.zeros((kp//128,ld),device='cuda')
                def call():
                    rc=att(int(dtype==torch.float16),qv.data_ptr(),kv.data_ptr(),vv.data_ptr(),out.data_ptr(),scales.data_ptr(),m,n,d,kp,ld,causal,torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                call();torch.cuda.synchronize();_,ws,_,want,_=quantize(q,normal,2);decoded=out.float()*scales[:,:m].t().repeat_interleave(128,1);cos=float(torch.nn.functional.cosine_similarity(decoded.reshape(1,-1),want.reshape(1,-1)));assert cos>=.999
                torch.testing.assert_close(scales[:,:m],ws[:,:m],rtol=.02,atol=1e-7);cg=gemmcheck(out,scales,normal,m,d,kp,ld)
                records.append({'kind':'Attention','dtype':str(dtype),'M':m,'N':n,'D':d,'causal':causal,'cosine':cos,'gemm_cosine':cg,**timing(call),'status':'FUSED_GEMM_PASS'})
    assert gl.destroy_blas(handle)==0;(RESULTS/'upstream-fusion-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('UPSTREAM_FUSION_PASS',len(records))
if __name__=='__main__':main()
