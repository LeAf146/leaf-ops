# 为 FP8 GEMM、量化与融合阶段构造 Compute Sanitizer 安全检查用例。
import ctypes
import torch
from validation import *
from validate_quant import load as quant_load,quantize

def main():
    for stage in STAGES:
        idx=STAGES.index(stage);mode=0 if idx==1 else 1 if idx==2 else 2
        lib,fn=load(stage);handle=ctypes.c_void_p();assert lib.create_blas(ctypes.byref(handle))==0
        for m,n,k in ((1,1,1),(17,129,257),(129,576,257)):
            for dtype in (torch.bfloat16,torch.float16):
                x=prepare(m,n,k,mode,dtype);x['a'].view(torch.uint8).zero_();x['b'].view(torch.uint8).zero_();bias=torch.zeros(n,device='cuda');assert invoke(fn,x,handle,bias,2)==0;torch.cuda.synchronize()
        assert lib.destroy_blas(handle)==0
    lib,fn=load('step17_decode_weight_reuse');handle=ctypes.c_void_p();assert lib.create_blas(ctypes.byref(handle))==0
    for dtype in (torch.bfloat16,torch.float16):
        for m,n,k in ((1,1,1),(8,129,257)):
            x=prepare(m,n,k,2,dtype);x['a'].view(torch.uint8).zero_();x['b'].view(torch.uint8).zero_();assert invoke(fn,x,handle)==0;torch.cuda.synchronize()
    assert lib.destroy_blas(handle)==0
    lib,q,h,up=quant_load()
    for dtype in (torch.bfloat16,torch.float16):
        for is_b in (0,1):
            x=torch.zeros((17,257),device='cuda',dtype=dtype)
            for mode in (0,1,2):
                values,sc,e8,decoded,call=quantize(q,x,mode,is_b,1,1);copy=torch.empty_like(sc);assert up(e8.data_ptr(),copy.data_ptr(),copy.numel(),torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
            rotated=torch.empty((17,384),device='cuda',dtype=dtype);assert h(int(dtype==torch.float16),x.data_ptr(),rotated.data_ptr(),17,257,384,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
    f4=ctypes.CDLL(str(ROOT/'step07_nvfp4/build/operator.so'));fn=f4.quant_nvfp4;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_int]*3+[ctypes.c_void_p];fn.restype=ctypes.c_int
    x=torch.zeros((17,257),device='cuda',dtype=torch.bfloat16);pack=torch.empty((17,136),device='cuda',dtype=torch.uint8);scale=torch.empty((17,17),device='cuda',dtype=torch.float8_e4m3fn);glob=torch.empty(1,device='cuda');assert fn(0,x.data_ptr(),pack.data_ptr(),scale.data_ptr(),glob.data_ptr(),17,257,272,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
    dec=f4.dequant_nvfp4;dec.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*2+[ctypes.c_void_p];dec.restype=ctypes.c_int;decoded=torch.empty((17,272),device='cuda');assert dec(pack.data_ptr(),scale.data_ptr(),glob.data_ptr(),decoded.data_ptr(),17,272,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
    for stage in ('step08_upstream_fusions','step15_fused_rotation'):
        fl=ctypes.CDLL(str(ROOT/stage/'build/operator.so'));fn=fl.fused_upstream_quant;fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6+[ctypes.c_int]*4+[ctypes.c_float,ctypes.c_void_p];fn.restype=ctypes.c_int
        gamma=torch.ones(257,device='cuda',dtype=x.dtype);res=torch.zeros_like(x);gate=torch.ones_like(x);qo=torch.empty((17,384),device='cuda',dtype=torch.float8_e4m3fn);qs=torch.zeros((3,20),device='cuda')
        for kind in (0,1):assert fn(0,kind,x.data_ptr(),res.data_ptr(),gamma.data_ptr(),gate.data_ptr(),qo.data_ptr(),qs.data_ptr(),17,257,384,20,1e-6,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
        att=fl.fused_attention_quant;att.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5+[ctypes.c_int]*6+[ctypes.c_void_p];att.restype=ctypes.c_int
        qi=torch.zeros((7,128),device='cuda',dtype=torch.float16);kv=torch.zeros((17,128),device='cuda',dtype=qi.dtype);qo=torch.empty((7,128),device='cuda',dtype=torch.float8_e4m3fn);qs=torch.zeros((1,8),device='cuda');assert att(1,qi.data_ptr(),kv.data_ptr(),kv.data_ptr(),qo.data_ptr(),qs.data_ptr(),7,17,128,128,8,1,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
    fl=ctypes.CDLL(str(ROOT/'step16_fp8_output_bias_stochastic/build/operator.so'));fn=fl.fp8_gemm_quant;fn.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*9+[ctypes.c_uint,ctypes.c_void_p];fn.restype=ctypes.c_int;x=prepare(17,129,257,2,torch.bfloat16);x['a'].view(torch.uint8).zero_();x['b'].view(torch.uint8).zero_();out=torch.empty((17,256),device='cuda',dtype=torch.float8_e4m3fn);os=torch.zeros((2,20),device='cuda');bias=torch.zeros(129,device='cuda');assert fn(x['a'].data_ptr(),x['b'].data_ptr(),x['sa'].data_ptr(),x['sb'].data_ptr(),out.data_ptr(),os.data_ptr(),bias.data_ptr(),17,129,257,x['kp'],256,x['ald'],x['bld'],20,1,17,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
    print('ALL_FP8_GEMM_SAFETY_PASS',flush=True)
if __name__=='__main__':main()
