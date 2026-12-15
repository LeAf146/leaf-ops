"""ctypes runtime for compiled W8A8 GEMM stage libraries."""
import ctypes
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent

STAGES = ['step00_dequant_bf16','step01_fp8_tensor','step02_token_channel','step03_block_promotion','step04_persistent','step05_l2_swizzle','step09_async_pipeline']

def load(stage):
    lib = ctypes.CDLL(str(ROOT / stage / 'build/libgemm.so'))
    fn = lib.run_gemm
    fn.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*9 + [ctypes.c_void_p,ctypes.c_int] + [ctypes.c_void_p]*5
    fn.restype = ctypes.c_int
    lib.create_blas.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.create_blas.restype = ctypes.c_int
    lib.destroy_blas.argtypes = [ctypes.c_void_p]
    lib.destroy_blas.restype = ctypes.c_int
    return lib, fn

def invoke(fn, x, handle, bias=None, act=0):
    return fn(x['a'].data_ptr(), x['b'].data_ptr(), x['sa'].data_ptr(), x['sb'].data_ptr(), x['out'].data_ptr(), *[x[k] for k in ('m','n','k','kp','np','ald','bld','mode')], int(x['dtype']==torch.float16), bias.data_ptr() if bias is not None else None, act, x['da'].data_ptr(), x['db'].data_ptr(), x['dc'].data_ptr(), handle, torch.cuda.current_stream().cuda_stream)
