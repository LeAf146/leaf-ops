# 在 Hopper SM90 上验证并计时 QKNormRoPE 的 PDL 阶段，其他架构显式跳过。
import ctypes,json
import torch
from validation import ROOT,RESULTS,Args,Params,case,check,reference
from validate_fusions import measure

def main():
    if torch.cuda.get_device_capability()[0]!=9:
        print('PDL_NOT_EXECUTED: requires SM90; current',torch.cuda.get_device_name());return
    lib=ctypes.CDLL(str(ROOT/'step6_sm90_pdl/operator-sm90a.so'));fn=lib.qkr_pdl
    fn.argtypes=[ctypes.c_int,Args,Params,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p];fn.restype=ctypes.c_int
    records=[]
    for dtype in (torch.float16,torch.bfloat16):
        for m in (1,8,64,128):
            for d in (64,128,256):
                a,p,t=case(m=m,hq=32,hk=8,d=d,dtype=dtype);q,k,v=reference(p,t)
                copy=torch.empty_like(t['input']);tail=torch.empty(128*256,device='cuda')
                def call():
                    rc=fn(int(dtype==torch.bfloat16),a,p,copy.data_ptr(),tail.data_ptr(),torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                call();torch.cuda.synchronize();torch.testing.assert_close(t['qo'],q,rtol=.02 if dtype==torch.bfloat16 else .003,atol=.003);torch.testing.assert_close(t['ko'],k,rtol=.02 if dtype==torch.bfloat16 else .003,atol=.003);assert torch.equal(t['vo'],v)
                records.append({'dtype':str(dtype),'m':m,'d':d,**measure(call),'status':'PASS'})
    (RESULTS/'pdl-sm90-validation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
