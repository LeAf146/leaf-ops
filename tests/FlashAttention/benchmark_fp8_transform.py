# 测量不同输入形状下 FP8 量化及可选 Hadamard 变换的耗时。
import ctypes,json
import torch
from validation import ROOT,RESULTS,measure

def main():
    torch.manual_seed(146);lib=ctypes.CDLL(str(ROOT/'step6_hopper_fp8/operator.so'));fn=lib.fp8_hadamard;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*3+[ctypes.c_int]*3+[ctypes.c_void_p];fn.restype=ctypes.c_int;records=[]
    for dtype in (torch.float16,torch.bfloat16):
        for rows in (1,128,8192):
            x=torch.randn((rows,128),device='cuda',dtype=dtype);q=torch.empty(x.shape,device='cuda',dtype=torch.float8_e4m3fn);s=torch.empty(rows,device='cuda')
            for rotation in (0,1):
                def call():
                    rc=fn(1 if dtype==torch.float16 else 2,x.data_ptr(),q.data_ptr(),s.data_ptr(),rows,128,rotation,torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                records.append({'dtype':str(dtype),'rows':rows,'D':128,'rotation':rotation,**measure(call)})
    (RESULTS/'fp8-transform-timings.json').write_text(json.dumps(records,indent=2)+'\n');print('FP8_TRANSFORM_TIMINGS',len(records))
if __name__=='__main__':main()
