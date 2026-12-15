import json
from functools import lru_cache
import torch
from validation import ROOT,load,invoke

@lru_cache(None)
def table():
    path=ROOT/'results/grid-tuning.json'
    rows=json.loads(path.read_text()) if path.exists() else [];best={}
    for r in rows:
        key=(r['dtype'],r['m'],r['d'])
        if key not in best or r['median_ms']<best[key]['median_ms']:best[key]=r
    return best
@lru_cache(None)
def library():return load('step5_grid_tuning')

def run(dtype,args,params):
    record=table().get((str(dtype),params.T,params.D))
    if record:params.grid_order=record['grid'];params.warps=record['warps']
    else:params.grid_order=0;params.warps=4
    _,fn=library();rc=invoke(fn,args,params,dtype)
    if rc:raise RuntimeError(f'QKNormRoPE CUDA error={rc}')
    return 'step5_grid_tuning',params.grid_order,params.warps
