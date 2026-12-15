"""Load and invoke SiLUAndMul CUDA stage libraries without test dependencies."""
import ctypes
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent

def load(stage):
    lib=ctypes.CDLL(str(ROOT/stage/'libsilu.so'));fn=lib.launch
    fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*9+[ctypes.c_float]*4+[ctypes.c_int]+[ctypes.c_void_p]*2;fn.restype=ctypes.c_int
    return lib,fn

def run(fn,x,y,s,layout=0,act=0,exp_mode=0,narrow=1,alpha=1.702,beta=0.,limit=7.,linear_beta=1.,split=1,valid=None):
    return fn(x.data_ptr(),y.data_ptr(),s.data_ptr(),x.shape[0],y.shape[1],x.stride(0),y.stride(0),int(x.dtype==torch.float16),layout,act,exp_mode,narrow,alpha,beta,limit,linear_beta,split,valid.data_ptr() if valid is not None else None,torch.cuda.current_stream().cuda_stream)
