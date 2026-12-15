# 在 SM100 上验证两级 NVFP4 量化输入与原生 GEMM 的完整计算链路。
import ctypes,json
import torch
from validation import ROOT,RESULTS

def main():
    if torch.cuda.get_device_capability()[0]!=10:
        print('NVFP4_NATIVE_NOT_EXECUTED: requires SM100');return
    quant=ctypes.CDLL(str(ROOT/'step07_nvfp4/build/operator.so'));q=quant.quant_nvfp4;q.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_int]*3+[ctypes.c_void_p];q.restype=ctypes.c_int
    lib=ctypes.CDLL(str(ROOT/'step14_nvfp4_twolevel_native/operator.so'));gemm=lib.twolevel_nvfp4_gemm;gemm.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*3+[ctypes.c_void_p];gemm.restype=ctypes.c_int;records=[]
    for m,n,k in ((128,128,256),(256,256,512),(256,512,1024)):
        a=torch.randn((m,k),device='cuda',dtype=torch.bfloat16)*.1;b=torch.randn((n,k),device='cuda',dtype=a.dtype)*.1;kp=k
        pa=torch.empty((m,kp//2),device='cuda',dtype=torch.uint8);pb=torch.empty((n,kp//2),device='cuda',dtype=torch.uint8);sa=torch.empty((m,kp//16),device='cuda',dtype=torch.float8_e4m3fn);sb=torch.empty((n,kp//16),device='cuda',dtype=sa.dtype);ga=torch.empty(1,device='cuda');gb=torch.empty_like(ga)
        assert q(0,a.data_ptr(),pa.data_ptr(),sa.data_ptr(),ga.data_ptr(),m,k,kp,torch.cuda.current_stream().cuda_stream)==0;assert q(0,b.data_ptr(),pb.data_ptr(),sb.data_ptr(),gb.data_ptr(),n,k,kp,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
        out=torch.empty((m,n),device='cuda',dtype=torch.bfloat16)
        def call():
            rc=gemm(pa.data_ptr(),pb.data_ptr(),sa.data_ptr(),sb.data_ptr(),ga.data_ptr(),gb.data_ptr(),out.data_ptr(),m,n,kp,torch.cuda.current_stream().cuda_stream)
            if rc:raise RuntimeError(rc)
        call();torch.cuda.synchronize();want=a.float()@b.float().t();cos=float(torch.nn.functional.cosine_similarity(out.float().reshape(1,-1),want.reshape(1,-1)));assert cos>=.98
        records.append({'M':m,'N':n,'K':k,'cosine':cos,'max_abs':float((out.float()-want).abs().max()),'status':'SM100_NVFP4_PASS'})
    (RESULTS/'nvfp4-native-validation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
