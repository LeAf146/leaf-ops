# 验证 SiLUAndMul 融合 FP8 分组量化的输出、缩放因子与布局。
import ctypes,json
from pathlib import Path
import torch
from validation import inputs,reference
from validation import ROOT,RESULTS

def load(stage):
    lib=ctypes.CDLL(str(ROOT/stage/'libsilu.so'));fn=lib.launch_quant
    fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*11+[ctypes.c_float]*4+[ctypes.c_void_p]*2;fn.restype=ctypes.c_int
    return lib,fn

def call(fn,x,q,scales,group,transpose,layout=0,valid=None):
    return fn(x.data_ptr(),q.data_ptr(),scales.data_ptr(),x.shape[0],x.shape[1]//2,x.stride(0),scales.shape[1],int(x.dtype==torch.float16),group,int(transpose),layout,0,1,1,1.702,0.,7.,1.,valid.data_ptr() if valid is not None else None,torch.cuda.current_stream().cuda_stream)

def main():
    torch.manual_seed(146);records=[]
    for stage in ('step07_fp8_quant','step08_four_stage_quant'):
        lib,fn=load(stage);pipe=stage=='step08_four_stage_quant'
        for dtype in (torch.bfloat16,torch.float16):
            for group in (64,128):
                for d in ([group,group*2,group*3,group*4,group*5,7168] if pipe else [7,group,group+1,7168]):
                    for transpose in (False,True):
                        for layout in (range(2) if pipe else range(3)):
                            x,y,s=inputs(7,d,dtype)
                            q=torch.empty((7,d),device='cuda',dtype=torch.float8_e4m3fn)
                            ng=(d+group-1)//group;scales=torch.empty((ng,8) if transpose else (7,ng),device='cuda')
                            rc=call(fn,x,q,scales,group,transpose,layout);assert rc==0,rc;torch.cuda.synchronize()
                            want=reference(x,layout).float();v=torch.nn.functional.pad(want,(0,ng*group-d)).reshape(7,ng,group)
                            expected_scale=(v.abs().amax(-1)/448).clamp_min(1e-12)
                            got_scale=scales[:,:7].t() if transpose else scales
                            torch.testing.assert_close(got_scale,expected_scale,rtol=1e-6,atol=1e-12)
                            expected_q=(v/got_scale[:,:,None]).reshape(7,-1)[:,:d].to(torch.float8_e4m3fn)
                            codes=lambda z:z.view(torch.uint8).int();ordered=lambda z:torch.where(codes(z)>=128,-(codes(z)-128),codes(z))
                            ulp=int((ordered(q)-ordered(expected_q)).abs().max());assert ulp<=1,ulp
                            records.append({'stage':stage,'dtype':str(dtype),'group':group,'d':d,'transpose':transpose,'layout':layout,'fp8_ulp':ulp,'status':'PASS'})
        print(stage,'QUANT_PASS',flush=True)
    (RESULTS/'quant-validation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
