"""QKNormRoPE C ABI and ctypes calls, independent of test helpers."""
import ctypes
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent
class Params(ctypes.Structure):
    _fields_=[(key,ctypes.c_int) for key in ('T','Hq','Hk','D','R','stride','qoff','koff','voff','interleave','gemma','cache_type','paged','q_head_major','block_size','max_blocks','num_pages','grid_order','warps','cache_low_precision')]+[('eps',ctypes.c_float)]
class Args(ctypes.Structure):
    _fields_=[(key,ctypes.c_void_p) for key in ('input','qw','kw','cs','pos','seq','cache_pos','block_table','qo','ko','vo','scratch')]
def load(stage):
    lib=ctypes.CDLL(str(ROOT/stage/'operator.so'));fn=lib.qkr_run;fn.argtypes=[ctypes.c_int,Args,Params,ctypes.c_void_p];fn.restype=ctypes.c_int;return lib,fn

def invoke(fn,a,p,dtype):return fn(int(dtype==torch.bfloat16),a,p,torch.cuda.current_stream().cuda_stream)
