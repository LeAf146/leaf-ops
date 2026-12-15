"""Explicit shape dispatch. TMA may only be selected on Hopper SM90."""
import ctypes
from functools import lru_cache
import torch
try:
    from .runtime import load, invoke
except ImportError:  # Direct script / PYTHONPATH=AddRMSNorm usage.
    from runtime import load, invoke

@lru_cache(None)
def _loaded(stage):return load(stage)

def choose(x,r,w,prefer_tma=False,tma_threshold=4096):
    m,h=x.shape
    if prefer_tma and torch.cuda.get_device_capability(x.device)[0]==9 and m>=tma_threshold and h%128==0 and h<=16384 and x.stride(0)%8==0 and r.stride(0)%8==0 and x.data_ptr()%16==0 and r.data_ptr()%16==0:
        return 'step5_tma_pipeline'
    # Most 4090 shapes favor two-pass vectorization; resident only has small,
    # statistically weak wins. Keep selection stable rather than fitting noise.
    return 'step3_vector_policy'

def run(x,r,w,scratch=None,gemma=False,batch_invariant=False,prefer_tma=False,tma_threshold=4096):
    if x.dtype not in (torch.float16,torch.bfloat16) or r.dtype!=x.dtype or w.dtype!=x.dtype:raise ValueError('FP16/BF16 matching dtypes required')
    if x.ndim!=2 or r.shape!=x.shape or w.shape!=(x.shape[1],) or x.stride(1)!=1 or r.stride(1)!=1 or w.stride(0)!=1:raise ValueError('row-contiguous tensors and gain[H] required')
    if not x.is_cuda or not r.is_cuda or not w.is_cuda:raise ValueError('CUDA tensors required')
    stage=choose(x,r,w,prefer_tma,tma_threshold)
    _,fn=_loaded(stage)
    scratch=scratch if scratch is not None else torch.empty(max(x.shape[0],1),device=x.device,dtype=torch.float32)
    rc=invoke(fn,x,r,w,scratch,policy=int(batch_invariant),gemma=gemma)
    if rc:raise RuntimeError(f'{stage}: CUDA error {rc}')
    return stage
