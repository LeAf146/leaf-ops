# 为 Tensor Core、寄存器 P、软件指数与 FP8 变换阶段构造内存安全检查用例。
import ctypes
import torch
from validation import ROOT,RESULTS
from validate_partial_exp import Args

def main():
    for d in (64,128):
        B,H,Hk,M,N=1,4,2,17,31
        for dtype in (torch.float16,torch.bfloat16):
            q=torch.zeros((B,H,M,d),device='cuda',dtype=dtype);k=torch.zeros((B,Hk,N,d),device='cuda',dtype=dtype);v=torch.zeros_like(k)
            of=torch.empty((B,H,M,d),device='cuda');ot=torch.empty_like(q);acc=torch.empty_like(of);ql=torch.tensor([M],device='cuda',dtype=torch.int32);kl=torch.tensor([N],device='cuda',dtype=torch.int32);a=Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),of.data_ptr(),ql.data_ptr(),kl.data_ptr(),B,H,Hk,M,N,d,1,d**-.5);st=torch.cuda.current_stream().cuda_stream;dt=1 if dtype==torch.float16 else 2
            lib=ctypes.CDLL(str(ROOT/'step4b_tensor_mma/operator.so'));fn=lib.tensor_attention;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5+[ctypes.c_int]*7+[ctypes.c_void_p];fn.restype=ctypes.c_int
            assert fn(dt,q.data_ptr(),k.data_ptr(),v.data_ptr(),ot.data_ptr(),acc.data_ptr(),B,H,Hk,M,N,d,1,st)==0;torch.cuda.synchronize()
            for stage in ('step4c_register_p_mma','step4d_register_p_async'):
                lib=ctypes.CDLL(str(ROOT/stage/'operator.so'));fn=lib.register_p_attention;fn.argtypes=[ctypes.c_int,Args,ctypes.c_void_p];fn.restype=ctypes.c_int;assert fn(dt,a,st)==0;torch.cuda.synchronize()
            lib=ctypes.CDLL(str(ROOT/'step7b_partial_exp_lpt/operator.so'));fn=lib.partial_exp_forward;fn.argtypes=[ctypes.c_int,Args,ctypes.c_int,ctypes.c_int,ctypes.c_void_p];fn.restype=ctypes.c_int;assert fn(dt,a,25,1,st)==0;torch.cuda.synchronize()
            lib=ctypes.CDLL(str(ROOT/'step6_hopper_fp8/operator.so'));fn=lib.fp8_hadamard;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*3+[ctypes.c_int]*3+[ctypes.c_void_p];fn.restype=ctypes.c_int
            qi=torch.zeros((7,d),device='cuda',dtype=dtype);qo=torch.empty((7,d),device='cuda',dtype=torch.float8_e4m3fn);sc=torch.empty(7,device='cuda');assert fn(dt,qi.data_ptr(),qo.data_ptr(),sc.data_ptr(),7,d,1,st)==0;torch.cuda.synchronize()
            layout=lib.fp8_v_layout;layout.argtypes=[ctypes.c_void_p]*2+[ctypes.c_int]*3+[ctypes.c_void_p];layout.restype=ctypes.c_int;transposed=torch.empty((d,7),device='cuda',dtype=qo.dtype);assert layout(qo.data_ptr(),transposed.data_ptr(),7,d,1,st)==0;torch.cuda.synchronize()
    lib=ctypes.CDLL(str(ROOT/'step7d_native_two_sm/packing-sm89.so'));fn=lib.pack_regular_mha;fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*5+[ctypes.c_void_p];fn.restype=ctypes.c_int
    q=torch.zeros((131,256),device='cuda',dtype=torch.float16);k=torch.zeros((129,256),device='cuda',dtype=q.dtype);v=torch.zeros_like(k);pq=torch.empty((128,576),device='cuda',dtype=q.dtype);pc=torch.empty((129,576),device='cuda',dtype=q.dtype)
    assert fn(q.data_ptr(),k.data_ptr(),v.data_ptr(),pq.data_ptr(),pc.data_ptr(),131,129,256,128,0,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
    print('ADVANCED_KERNEL_SAFETY_PASS',flush=True)
if __name__=='__main__':main()
