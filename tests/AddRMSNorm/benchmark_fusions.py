# 比较 AddRMSNorm 融合与分离 FP8 量化的耗时，并验证无屏障非原地接口。
import ctypes
import json
from pathlib import Path
import torch
from validation import inputs,reference,load,invoke
from validation import ROOT, RESULTS

def time_graph(fn,restore):
    fn();torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph();a=torch.cuda.Event(enable_timing=True,external=True);b=torch.cuda.Event(enable_timing=True,external=True)
    with torch.cuda.graph(g):
        restore();a.record();fn();b.record()
    values=[]
    for i in range(25):
        g.replay();b.synchronize()
        if i>=5:values.append(a.elapsed_time(b))
    return {'median_ms':float(torch.tensor(values).median()),'samples_ms':values}

def main():
    torch.manual_seed(146)
    records=[]
    lib=ctypes.CDLL(str(ROOT/'step6_fp8_quant/librms.so'));qfn=lib.rms_quant
    qfn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*5+[ctypes.c_float]+[ctypes.c_int]*2+[ctypes.c_void_p];qfn.restype=ctypes.c_int
    base,bfn=load('step3_vector_policy')
    for dtype in (torch.bfloat16,torch.float16):
        for m in (1,32,1024,8192,65536):
            for h in (2048,4096,7168):
                x,r,w,s=inputs(m,h,dtype);x0=x.clone();r0=r.clone();q=torch.empty((m,h),device='cuda',dtype=torch.float8_e4m3fn)
                ld=(m+3)//4*4;scales=torch.empty((h//128,ld),device='cuda')
                def fused():
                    rc=qfn(x.data_ptr(),r.data_ptr(),w.data_ptr(),q.data_ptr(),scales.data_ptr(),m,h,h,h,ld,1e-6,int(dtype==torch.float16),0,torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                def split():
                    rc=invoke(bfn,x,r,w,s)
                    if rc:raise RuntimeError(rc)
                    groups=x.float().reshape(m,h//128,128)
                    sf=(groups.abs().amax(-1)/448).clamp_min(1e-12)
                    scales[:,:m].copy_(sf.t());q.copy_((groups/sf[:,:,None]).reshape(m,h))
                def restore():x.copy_(x0);r.copy_(r0)
                f=time_graph(fused,restore);u=time_graph(split,restore)
                records.append({'dtype':str(dtype),'m':m,'h':h,'fused':f,'unfused_torch_quant':u,'speedup':u['median_ms']/f['median_ms']})
                print('QUANT_TIMING',str(dtype),m,h,f['median_ms'],u['median_ms'],flush=True)
    (RESULTS/'quant-timings.json').write_text(json.dumps(records,indent=2)+'\n')
    # Exercise the barrier-free, out-of-place redundant-warp contract.
    lib=ctypes.CDLL(str(ROOT/'step4d_redundant_warps/librms.so'));fn=lib.rms_redundant_outplace
    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*4+[ctypes.c_float]+[ctypes.c_int]*2+[ctypes.c_void_p];fn.restype=ctypes.c_int
    for dtype in (torch.bfloat16,torch.float16):
        for m,h in ((1,127),(3,2048),(3,4096),(3,7168)):
            x,r,w,s=inputs(m,h,dtype);want,rr=reference(x,r,w);y=torch.empty_like(x);updated=torch.empty_like(r)
            rc=fn(x.data_ptr(),r.data_ptr(),y.data_ptr(),updated.data_ptr(),w.data_ptr(),m,h,h,h,1e-6,int(dtype==torch.float16),0,torch.cuda.current_stream().cuda_stream)
            assert rc==0;torch.cuda.synchronize();assert torch.equal(updated,rr)
            torch.testing.assert_close(y,want,rtol=.009 if dtype==torch.bfloat16 else .0015,atol=2e-6)
    print('BARRIER_FREE_OUTPLACE_PASS',flush=True)
if __name__=='__main__':main()
