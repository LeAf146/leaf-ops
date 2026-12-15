# 验证 GEMM 与 SiLUAndMul 融合后的 FP8、FP4 量化编码及缩放因子。
import ctypes,json
import torch
from validation import RESULTS,ROOT

def code4(x):
    levels=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.],device=x.device)
    dist=(x.abs()[...,None]-levels).abs();minimum=dist.amin(-1)
    # nearest even on exact tie
    idx=dist.argmin(-1)
    for i in (0,2,4,6):idx=torch.where(dist[...,i]==minimum,i,idx)
    return idx.byte()|(x.signbit().byte()<<3)

def main():
    torch.manual_seed(146);records=[]
    lib=ctypes.CDLL(str(ROOT/'step12_quant_gemm/libsilu.so'));fn=lib.launch_quant_gemm
    fn.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*4+[ctypes.c_float]+[ctypes.c_void_p];fn.restype=ctypes.c_int
    for dtype in (torch.bfloat16,torch.float16):
        for m,k,d in ((1,7,1),(3,33,17),(8,128,128),(7,129,257)):
            a=torch.randn((m,k),device='cuda',dtype=dtype)*.2;w=torch.randn((k,2*d),device='cuda',dtype=dtype)*.2
            projection=(a.double()@w.double()).to(dtype);v=((projection[:,:d].double()*torch.sigmoid(projection[:,:d].double())).to(dtype).double()*projection[:,d:].double()).to(dtype).float()
            q8=torch.empty((m,d),device='cuda',dtype=torch.float8_e4m3fn);s8=torch.empty((m,(d+127)//128),device='cuda')
            q4=torch.empty((m,(d+1)//2),device='cuda',dtype=torch.uint8);s4=torch.empty((m,(d+15)//16),device='cuda',dtype=torch.float8_e4m3fn);tensor_scale=.125
            rc=fn(a.data_ptr(),w.data_ptr(),q8.data_ptr(),s8.data_ptr(),q4.data_ptr(),s4.data_ptr(),m,k,d,int(dtype==torch.float16),tensor_scale,torch.cuda.current_stream().cuda_stream);assert rc==0;torch.cuda.synchronize()
            def padgroup(v,g):return torch.nn.functional.pad(v,(0,((d+g-1)//g)*g-d)).reshape(m,-1,g)
            v8=padgroup(v,128);want_s8=(v8.abs().amax(-1)/448).clamp_min(1e-12)
            torch.testing.assert_close(s8,want_s8,rtol=.015,atol=1e-8)
            decoded8=q8.float()*s8.repeat_interleave(128,dim=1)[:,:d]
            torch.testing.assert_close(decoded8,v,rtol=.16,atol=.002)
            want_s4=(padgroup(v,16).abs().amax(-1)/(6*tensor_scale)).clamp(1/512,448).to(torch.float8_e4m3fn)
            torch.testing.assert_close(s4.float(),want_s4.float(),rtol=.14,atol=.002)
            codes=torch.stack((q4&15,q4>>4),-1).reshape(m,-1)[:,:d]
            levels=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.],device='cuda');decoded4=levels[(codes&7).long()]*torch.where((codes&8)!=0,-1.,1.)*s4.float().repeat_interleave(16,1)[:,:d]*tensor_scale
            cosine=float(torch.nn.functional.cosine_similarity(decoded4.reshape(1,-1),v.reshape(1,-1))) if bool(v.abs().sum()) else 1.
            assert cosine>.97,cosine
            records.append({'dtype':str(dtype),'m':m,'k':k,'d':d,'fp4_cosine':cosine,'status':'PASS'})
    (RESULTS/'quant-gemm-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('QUANT_GEMM_PASS',len(records))
if __name__=='__main__':main()
