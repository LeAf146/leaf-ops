"""ctypes runtime for AddRMSNorm stage libraries; no test dependencies."""
import ctypes
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent

def load(stage):
    lib = ctypes.CDLL(str(ROOT / stage / 'librms.so'))
    fn = lib.rms_run
    fn.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*5 + [ctypes.c_float] + [ctypes.c_int]*4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return lib, fn

def invoke(fn, x, r, w, scratch, variant=0, policy=0, gemma=False, eps=1e-6):
    return fn(x.data_ptr(), r.data_ptr(), w.data_ptr(), scratch.data_ptr(), x.shape[0], x.shape[1], x.stride(0), r.stride(0), x.stride(0), eps, int(x.dtype==torch.float16), variant, policy, int(gemma), torch.cuda.current_stream().cuda_stream)
