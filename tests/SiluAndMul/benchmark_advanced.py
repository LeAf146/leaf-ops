# 比较 SiLUAndMul 的 torch.compile、FP8 量化及 GEMM 融合方案与分离参考链耗时。
import ctypes,importlib.util,json
import torch
from validation import RESULTS,ROOT,load,run,timing
from validate_quant import load as load_quant,call as call_quant

def measure(call):
    call();torch.cuda.synchronize();g=torch.cuda.CUDAGraph();a=torch.cuda.Event(enable_timing=True,external=True);b=torch.cuda.Event(enable_timing=True,external=True)
    with torch.cuda.graph(g):a.record();call();b.record()
    times=[]
    for i in range(25):
        g.replay();b.synchronize()
        if i>=5:times.append(a.elapsed_time(b))
    return {'median_ms':float(torch.tensor(times).median()),'samples_ms':times}

def main():
    torch.manual_seed(146);records=[]
    spec=importlib.util.spec_from_file_location('comparison',ROOT/'step13_compile_comparison/kernel.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);compiled=module.build()
    lib,base=load('step03_row_alignment')
    for dtype in (torch.bfloat16,torch.float16):
        for m,d in ((1,7168),(8,7168),(128,4096),(512,7168),(8192,7168)):
            x=torch.randn((m,2*d),device='cuda',dtype=dtype);expected=module.silu_mul(x);got=compiled(x)
            torch.testing.assert_close(got,expected,rtol=.01 if dtype==torch.bfloat16 else .002,atol=2e-5)
            records.append({'kind':'torch_compile','dtype':str(dtype),'m':m,'d':d,**measure(lambda:compiled(x)),'eager':measure(lambda:module.silu_mul(x)),'native':timing(base,m,d,dtype)})
            print('COMPILE_COMPARE',dtype,m,d,flush=True)
    quant=[]
    for stage in ('step07_fp8_quant','step08_four_stage_quant'):
        lib,fn=load_quant(stage)
        for dtype in (torch.bfloat16,torch.float16):
            for m,d in ((1,7168),(8,7168),(128,4096),(512,7168),(8192,7168)):
                for group in (64,128):
                    for transpose in (False,True):
                        x=torch.randn((m,2*d),device='cuda',dtype=dtype);q=torch.empty((m,d),device='cuda',dtype=torch.float8_e4m3fn);ng=d//group;scales=torch.empty((ng,(m+3)//4*4) if transpose else (m,ng),device='cuda')
                        def fused():
                            rc=call_quant(fn,x,q,scales,group,transpose)
                            if rc:raise RuntimeError(rc)
                        def split():
                            y=module.silu_mul(x).float().reshape(m,ng,group);sf=(y.abs().amax(-1)/448).clamp_min(1e-12);q.copy_((y/sf[:,:,None]).reshape(m,d));scales[:,:m].copy_(sf.t()) if transpose else scales.copy_(sf)
                        quant.append({'stage':stage,'dtype':str(dtype),'m':m,'d':d,'group':group,'transpose':transpose,'fused':measure(fused),'unfused_torch':measure(split)})
            print(stage,dtype,'TIMING_PASS',flush=True)
    gemms=[]
    for stage in ('step09_gemm_epilogue','step10_weight_interleave','step11_moe_gemm'):
        lib=ctypes.CDLL(str(ROOT/stage/'libsilu.so'));fn=lib.launch_gemm;fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*8+[ctypes.c_float]*4+[ctypes.c_void_p];fn.restype=ctypes.c_int
        for dtype in (torch.bfloat16,torch.float16):
            for m,k,d in ((1,128,128),(8,256,128),(128,256,256)):
                e=3 if stage=='step11_moe_gemm' else 1;a=torch.randn((m,k),device='cuda',dtype=dtype)*.2;w=torch.randn((e,k,2*d),device='cuda',dtype=dtype)*.2;experts=torch.arange(m,device='cuda',dtype=torch.int32)%e;valid=torch.ones(m,device='cuda',dtype=torch.int32);out=torch.empty((m,d),device='cuda',dtype=dtype)
                used=torch.stack((w[:,:,:d],w[:,:,d:]),-1).reshape(e,k,2*d).contiguous() if stage=='step10_weight_interleave' else w
                def fused():
                    rc=fn(a.data_ptr(),used.data_ptr(),out.data_ptr(),experts.data_ptr(),valid.data_ptr(),m,k,d,e,int(dtype==torch.float16),0,1,1,1.702,0.,7.,1.,torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                def split():
                    if e==1:out.copy_(module.silu_mul(a@w[0]))
                    else:
                        all_projections=torch.matmul(a[None],w);selected=all_projections[experts,torch.arange(m,device='cuda')];out.copy_(module.silu_mul(selected))
                gemms.append({'stage':stage,'dtype':str(dtype),'m':m,'k':k,'d':d,'fused':measure(fused),'unfused_torch':measure(split)})
        print(stage,'TIMING_PASS',flush=True)
    (RESULTS/'advanced-timings.json').write_text(json.dumps({'compile':records,'quant':quant,'gemm':gemms},indent=2)+'\n')
if __name__=='__main__':main()
