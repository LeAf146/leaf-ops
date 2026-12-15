# 验证归一化或激活与 Hadamard、FP8 量化的融合结果及双侧旋转后的 GEMM 等价性。
import ctypes,json
import torch
from validation import ROOT,RESULTS,load,invoke,timing
from validate_quant import load as quant_load,quantize,rotate_reference

def main():
    torch.manual_seed(137);lib=ctypes.CDLL(str(ROOT/'step15_fused_rotation/build/operator.so'));fn=lib.fused_upstream_quant;fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6+[ctypes.c_int]*4+[ctypes.c_float,ctypes.c_void_p];fn.restype=ctypes.c_int
    qlib,q,_,_=quant_load();gl,gfn=load('step03_block_promotion');handle=ctypes.c_void_p();assert gl.create_blas(ctypes.byref(handle))==0;records=[]
    for dtype in (torch.bfloat16,torch.float16):
        for m,d in ((1,128),(7,257),(32,2048)):
            kp=(d+127)//128*128;ld=(m+3)//4*4;x=torch.randn((m,d),device='cuda',dtype=dtype)*.5;r0=torch.randn_like(x)*.5;r=r0.clone();gamma=torch.randn(d,device='cuda',dtype=dtype)*.1+1;gate=torch.randn_like(x);out=torch.empty((m,kp),device='cuda',dtype=torch.float8_e4m3fn);sc=torch.zeros((kp//128,ld),device='cuda')
            for kind in (0,1):
                if not kind:
                    residual=(x.float()+r0.float()).to(dtype);normal=(residual.float()*torch.rsqrt(residual.float().square().mean(-1,keepdim=True)+1e-6)*gamma.float()).to(dtype)
                else:normal=(torch.nn.functional.silu(x.float())*gate.float()).to(dtype)
                def call():
                    if not kind:r.copy_(r0)
                    rc=fn(int(dtype==torch.float16),kind,x.data_ptr(),r.data_ptr() if not kind else None,gamma.data_ptr(),gate.data_ptr(),out.data_ptr(),sc.data_ptr(),m,d,kp,ld,1e-6,torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                call();torch.cuda.synchronize();refrot=rotate_reference(normal).to(dtype);decoded=out.float()*sc[:,:m].t().repeat_interleave(128,1);cos=float(torch.nn.functional.cosine_similarity(decoded.reshape(1,-1),refrot.float().reshape(1,-1)));assert cos>=.999
                # B uses precisely the same signed Hadamard, which is necessary
                # to preserve the original GEMM. Only rotating A is incorrect.
                b=torch.randn((129,d),device='cuda',dtype=dtype)*.2;br=rotate_reference(b).to(dtype);qb,sb,_,db,_=quantize(q,br,2,is_b=1);c=torch.empty((m,129),device='cuda',dtype=dtype)
                p=dict(a=out,b=qb,sa=sc,sb=sb,out=c,da=c,db=c,dc=c,m=m,n=129,k=kp,kp=kp,np=129,ald=ld,bld=sb.shape[1],mode=2,dtype=dtype)
                assert invoke(gfn,p,handle)==0;torch.cuda.synchronize();want=normal.float()@b.float().t();cosgemm=float(torch.nn.functional.cosine_similarity(c.float().reshape(1,-1),want.reshape(1,-1)));assert cosgemm>=.999
                records.append({'dtype':str(dtype),'kind':'AddRMSNorm' if kind==0 else 'SiLUAndMul','M':m,'K':d,'rotation_quant_cosine':cos,'original_gemm_cosine':cosgemm,**timing(call),'status':'FUSED_ROTATION_GEMM_PASS'})
    assert gl.destroy_blas(handle)==0;(RESULTS/'fused-rotation-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('FUSED_ROTATION_PASS',len(records))
if __name__=='__main__':main()
