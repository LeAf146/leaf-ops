# 验证 SiLUAndMul 的激活舍入与指数精度契约，并记录相关误差和耗时。
import ctypes,json
import torch
from validation import RESULTS,ROOT,load,run,inputs
from benchmark_advanced import measure

def main():
    torch.manual_seed(146);records=[]
    # Compare the precise-exp/activation-narrowed contract against the actual
    # PyTorch split operator. Fast exp modes are reported separately.
    for stage in ('step00_two_kernel','step01_scalar_fused','step02_vector128','step03_row_alignment','step05_row_split','step06_model_variants'):
        lib,fn=load(stage)
        for dtype in (torch.bfloat16,torch.float16):
            for exp in (0,1,2):
                x,y,s=inputs(32,7168,dtype);want=torch.nn.functional.silu(x[:,:7168])*x[:,7168:]
                assert run(fn,x,y,s,exp_mode=exp,split=4)==0;torch.cuda.synchronize()
                diffs=int((y.view(torch.int16)!=want.view(torch.int16)).sum())
                records.append({'stage':stage,'dtype':str(dtype),'exp':exp,'elements':y.numel(),'bit_different':diffs,'max_abs':float((y.float()-want.float()).abs().max())})
                if exp==0:assert diffs==0,f'precise path differs: {stage} {dtype} {diffs}'
    lib=ctypes.CDLL(str(ROOT/'step12_quant_gemm/libsilu.so'));fn=lib.launch_quant_gemm
    fn.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*4+[ctypes.c_float]+[ctypes.c_void_p];fn.restype=ctypes.c_int
    timing=[]
    for dtype in (torch.bfloat16,torch.float16):
        for m,k,d in ((1,128,128),(8,256,128),(128,256,256)):
            a=torch.randn((m,k),device='cuda',dtype=dtype);w=torch.randn((k,2*d),device='cuda',dtype=dtype);q8=torch.empty((m,d),device='cuda',dtype=torch.float8_e4m3fn);s8=torch.empty((m,(d+127)//128),device='cuda');q4=torch.empty((m,(d+1)//2),device='cuda',dtype=torch.uint8);s4=torch.empty((m,(d+15)//16),device='cuda',dtype=torch.float8_e4m3fn)
            def fused():
                rc=fn(a.data_ptr(),w.data_ptr(),q8.data_ptr(),s8.data_ptr(),q4.data_ptr(),s4.data_ptr(),m,k,d,int(dtype==torch.float16),1.,torch.cuda.current_stream().cuda_stream)
                if rc:raise RuntimeError(rc)
            timing.append({'dtype':str(dtype),'m':m,'k':k,'d':d,**measure(fused)})
    (RESULTS/'torch-bitexact.json').write_text(json.dumps(records,indent=2)+'\n')
    (RESULTS/'quant-gemm-timings.json').write_text(json.dumps(timing,indent=2)+'\n')
    print('PYTORCH_PRECISE_BIT_EXACT_PASS',len(records),'QUANT_GEMM_TIMING',len(timing),flush=True)
if __name__=='__main__':main()
