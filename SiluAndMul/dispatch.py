import json
from functools import lru_cache
import torch
from validation import ROOT,load,run as invoke

@lru_cache(None)
def _table():
    p=ROOT/'results/split-activation-timings.json'
    if not p.exists():return {}
    rows=json.loads(p.read_text());groups={}
    for r in rows:
        key=(r['dtype'],r['act'],r['m'],r['d'])
        if key not in groups or r['median_ms']<groups[key]['median_ms']:groups[key]=r
    return {k:v['split'] for k,v in groups.items()}

@lru_cache(None)
def _loaded(stage):return load(stage)

def run(x,y,scratch=None,layout=0,act=0,fast=False,allow_split=False,valid=None,**params):
    if not x.is_cuda or not y.is_cuda or x.ndim!=2 or y.ndim!=2 or x.shape!=(y.shape[0],y.shape[1]*2) or x.dtype!=y.dtype or x.dtype not in (torch.float16,torch.bfloat16):raise ValueError('matching CUDA FP16/BF16 tensors [M,2d] and [M,d] required')
    if x.stride(1)!=1 or y.stride(1)!=1:raise ValueError('inner stride1 required')
    key=(str(x.dtype),act,x.shape[0],y.shape[1]);split=_table().get(key,1) if allow_split else 1
    # Splitting is explicitly opt-in; the table has only measured local shapes.
    stage='step05_row_split' if split>1 else 'step03_row_alignment'
    _,fn=_loaded(stage);scratch=scratch if scratch is not None else torch.empty_like(y)
    rc=invoke(fn,x,y,scratch,layout=layout,act=act,exp_mode=int(fast),split=split,valid=valid,**params)
    if rc:raise RuntimeError(f'{stage} returned CUDA error {rc}')
    return stage,split
