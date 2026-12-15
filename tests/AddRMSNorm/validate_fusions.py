# 验证 AddRMSNorm 融合 FP8 量化和 norm-GEMM 的数值结果、残差写回及计时。
import ctypes
import json
from pathlib import Path
import torch
from validation import inputs,reference,load

from validation import ROOT, RESULTS

def quant():
    lib=ctypes.CDLL(str(ROOT/'step6_fp8_quant/librms.so'));fn=lib.rms_quant
    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*5+[ctypes.c_float]+[ctypes.c_int]*2+[ctypes.c_void_p];fn.restype=ctypes.c_int
    records=[]
    for dtype in (torch.bfloat16,torch.float16):
        for m,h in ((0,129),(1,128),(3,129),(32,2048),(128,4096),(17,7168),(3,16384)):
            for offset,strided in ((0,False),(1,False),(0,True)):
                x,r,w,s=inputs(m,h,dtype,strided,offset);want,rr=reference(x,r,w)
                q=torch.empty((m,h),device='cuda',dtype=torch.float8_e4m3fn)
                ld=((m+3)//4)*4;scales=torch.empty(((h+127)//128,max(ld,4)),device='cuda')
                rc=fn(x.data_ptr(),r.data_ptr(),w.data_ptr(),q.data_ptr(),scales.data_ptr(),m,h,x.stride(0),r.stride(0),max(ld,4),1e-6,int(dtype==torch.float16),0,torch.cuda.current_stream().cuda_stream)
                if rc:raise RuntimeError(rc)
                torch.cuda.synchronize();assert torch.equal(r,rr)
                torch.testing.assert_close(x,want,rtol=.009 if dtype==torch.bfloat16 else .0015,atol=2e-6)
                if not m:continue
                # Quantization must exactly correspond to the actual saved norm output,
                # independently checking dtype narrowing, tail group and transposed layout.
                padded=torch.nn.functional.pad(x.float(),(0,((h+127)//128)*128-h)).reshape(m,-1,128)
                expected_scale=(padded.abs().amax(-1)/448).clamp_min(1e-12)
                torch.testing.assert_close(scales[:,:m].t(),expected_scale,rtol=1e-6,atol=1e-12)
                expected_q=(padded/scales[:,:m].t()[:,:,None]).reshape(m,-1)[:,:h].to(torch.float8_e4m3fn)
                codes=q.view(torch.uint8).int();refcodes=expected_q.view(torch.uint8).int()
                ordered=lambda c: torch.where(c<128,c,-(c-128))
                ulp=(ordered(codes)-ordered(refcodes)).abs()
                max_ulp=int(ulp.max())
                assert max_ulp<=1, f'FP8 max ULP={max_ulp}'
                records.append(dict(dtype=str(dtype),m=m,h=h,offset=offset,strided=strided,fp8_max_ulp=max_ulp,fp8_differing=int((ulp>0).sum()),status='PASS'))
    print('QUANT_PASS',len(records),flush=True);return records

def gemm():
    lib=ctypes.CDLL(str(ROOT/'step7_norm_gemm/librms.so'));fn=lib.rms_gemm
    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*5+[ctypes.c_float]+[ctypes.c_int]*3+[ctypes.c_void_p];fn.restype=ctypes.c_int
    records=[]
    for dtype in (torch.bfloat16,torch.float16):
        for m,h,n in ((1,7,1),(3,129,33),(16,256,128),(3,2048,17),(1,4096,128),(1,7168,64),(1,16384,17),(1,128,4096)):
            for variant in (0,1):
                x,r,w,s=inputs(m,h,dtype);x0=x.clone();r0=r.clone();weights=torch.randn((h,n),device='cuda',dtype=dtype)*.02
                rr=(x0.double()+r0.double()).to(dtype)
                expected=((rr.double()*w.double())@weights.double())*torch.rsqrt(rr.double().square().mean(-1,keepdim=True)+1e-6)
                out=torch.empty((m,n),device='cuda',dtype=dtype)
                def run():
                    return fn(x.data_ptr(),r.data_ptr(),w.data_ptr(),weights.data_ptr(),out.data_ptr(),m,h,n,x.stride(0),r.stride(0),1e-6,int(dtype==torch.float16),variant,0,torch.cuda.current_stream().cuda_stream)
                rc=run()
                if rc:raise RuntimeError(rc)
                torch.cuda.synchronize();assert torch.equal(r,rr)
                # Folded RMS uses no materialized rounded y; TF32 additionally rounds the gain product.
                torch.testing.assert_close(out.float(),expected.float(),rtol=.015 if dtype==torch.bfloat16 else .005,atol=.0015)
                graph=torch.cuda.CUDAGraph();a=torch.cuda.Event(enable_timing=True,external=True);b=torch.cuda.Event(enable_timing=True,external=True)
                with torch.cuda.graph(graph):
                    r.copy_(r0);a.record();run();b.record()
                times=[]
                for it in range(15):
                    graph.replay();b.synchronize()
                    if it>=5:times.append(a.elapsed_time(b))
                records.append(dict(dtype=str(dtype),m=m,h=h,n=n,variant=variant,max_abs_err=float((out.float()-expected.float()).abs().max()),median_ms=float(torch.tensor(times).median()),samples_ms=times,status='PASS'))
    print('FOLDED_GEMM_PASS',len(records),flush=True);return records

if __name__=='__main__':
    torch.manual_seed(146)
    result={'quant':quant(),'gemm':gemm()}
    (RESULTS/'fusion-validation.json').write_text(json.dumps(result,indent=2)+'\n')
