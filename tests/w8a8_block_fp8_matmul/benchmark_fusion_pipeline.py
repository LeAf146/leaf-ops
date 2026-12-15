# 比较上游归一化或激活、可选旋转、量化及 GEMM 融合链路的分段与整体耗时。
import ctypes,json
import torch
from validation import ROOT,RESULTS,timing,prepare
from validate_quant import load as qload,quantize,rotate_reference
from validation import load as gemmload,invoke

def main():
 torch.manual_seed(137);qlib,qfn,_,_=qload();glib,gfn=gemmload('step03_block_promotion');handle=ctypes.c_void_p();assert glib.create_blas(ctypes.byref(handle))==0;records=[]
 for stage in ('step08_upstream_fusions','step15_fused_rotation'):
  ul=ctypes.CDLL(str(ROOT/stage/'build/operator.so'));up=ul.fused_upstream_quant
  up.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6+[ctypes.c_int]*4+[ctypes.c_float,ctypes.c_void_p];up.restype=ctypes.c_int
  for dtype in (torch.bfloat16,torch.float16):
   for m,k,n,kind in ((1,128,128,0),(8,512,576,0),(128,1024,1024,1),(1024,1024,1024,1)):
    kp=k;ld=(m+3)//4*4;x=torch.randn((m,k),device='cuda',dtype=dtype)*.3;res0=torch.randn_like(x)*.1;res=res0.clone();gamma=torch.randn(k,device='cuda',dtype=dtype)*.05+1;gate=torch.randn_like(x);qa=torch.empty((m,kp),device='cuda',dtype=torch.float8_e4m3fn);sa=torch.zeros((kp//128,ld),device='cuda')
    rawb=torch.randn((n,k),device='cuda',dtype=dtype)*.2
    if stage=='step15_fused_rotation':rawb=rotate_reference(rawb).to(dtype)
    qb,sb,_,bd,_=quantize(qfn,rawb,2,is_b=1)
    c=torch.empty((m,n),device='cuda',dtype=dtype);da=torch.empty((m,kp),device='cuda',dtype=torch.bfloat16);db=torch.empty((n,kp),device='cuda',dtype=torch.bfloat16);dc=torch.empty((m,n),device='cuda');ql=torch.empty(1,device='cuda',dtype=torch.int32);kl=torch.empty(1,device='cuda',dtype=torch.int32)
    a={'a':qa,'b':qb,'sa':sa,'sb':sb,'out':c,'da':da,'db':db,'dc':dc,'m':m,'n':n,'k':k,'kp':kp,'np':n,'ald':ld,'bld':sb.shape[1],'mode':2,'dtype':dtype}
    if kind==0:refinput=(x.float()+res0.float()).to(dtype);normal=(refinput.float()*torch.rsqrt(refinput.float().square().mean(-1,keepdim=True)+1e-6)*gamma.float()).to(dtype)
    else:normal=(torch.nn.functional.silu(x.float())*gate.float()).to(dtype)
    if stage=='step15_fused_rotation':normal=rotate_reference(normal).to(dtype)
    want=normal.float()@rawb.float().t()
    def only_up():
     if kind==0:res.copy_(res0)
     rc=up(int(dtype==torch.float16),kind,x.data_ptr(),res.data_ptr() if kind==0 else None,gamma.data_ptr(),gate.data_ptr(),qa.data_ptr(),sa.data_ptr(),m,k,kp,ld,1e-6,torch.cuda.current_stream().cuda_stream)
     if rc:raise RuntimeError(rc)
    def only_gemm():
     rc=invoke(gfn,a,handle)
     if rc:raise RuntimeError(rc)
    def chain():only_up();only_gemm()
    chain();torch.cuda.synchronize();cos=float(torch.nn.functional.cosine_similarity(c.float().reshape(1,-1),want.reshape(1,-1)));assert cos>=.999
    rec={'stage':stage,'dtype':str(dtype),'M':m,'N':n,'K':k,'fusion':'AddRMSNorm' if kind==0 else 'SiLUAndMul','cosine':cos,'quant_plus_gemm_ms':timing(chain),'quant_only_ms':timing(only_up),'gemm_only_ms':timing(only_gemm),'status':'PASS'};records.append(rec);print(stage,dtype,m,k,n,rec['quant_plus_gemm_ms']['median_ms'],flush=True)
 assert glib.destroy_blas(handle)==0;(RESULTS/'upstream-fusion-pipeline-timings.json').write_text(json.dumps(records,indent=2)+'\n');print('UPSTREAM_FUSION_PIPELINE_PASS',len(records))
if __name__=='__main__':main()
