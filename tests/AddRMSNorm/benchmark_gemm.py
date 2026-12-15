# 对比 AddRMSNorm-GEMM 融合实现与分离参考链的 CUDA Graph 耗时。
import ctypes,json
from pathlib import Path
import torch
from validation import inputs
from benchmark_fusions import time_graph
from validation import ROOT, RESULTS

def main():
    torch.manual_seed(146)
    lib=ctypes.CDLL(str(ROOT/'step7_norm_gemm/librms.so'));fn=lib.rms_gemm
    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*5+[ctypes.c_float]+[ctypes.c_int]*3+[ctypes.c_void_p];fn.restype=ctypes.c_int
    records=[]
    for dtype in (torch.bfloat16,torch.float16):
        for m,h,n in ((1,2048,128),(32,4096,128),(1024,2048,128),(1,128,4096)):
            for variant in (0,1):
                x,r,w,s=inputs(m,h,dtype);r0=r.clone();weights=torch.randn((h,n),device='cuda',dtype=dtype)*.02;out=torch.empty((m,n),device='cuda',dtype=dtype)
                def fused():
                    rc=fn(x.data_ptr(),r.data_ptr(),w.data_ptr(),weights.data_ptr(),out.data_ptr(),m,h,n,h,h,1e-6,int(dtype==torch.float16),variant,0,torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                def split():
                    r.copy_((x.float()+r.float()).to(dtype))
                    rr=r.float()
                    normalized=rr*torch.rsqrt(rr.square().mean(-1,keepdim=True)+1e-6)*w.float()
                    out.copy_(normalized@weights.float())
                a=time_graph(fused,lambda:r.copy_(r0));b=time_graph(split,lambda:r.copy_(r0))
                records.append({'dtype':str(dtype),'m':m,'h':h,'n':n,'variant':variant,'fused':a,'unfused_fp32_torch':b,'speedup':b['median_ms']/a['median_ms']})
                print('GEMM_TIMING',str(dtype),m,h,n,variant,a['median_ms'],b['median_ms'],flush=True)
    (RESULTS/'gemm-timings.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
