# 验证 SiLUAndMul 普通与量化阶段对行填充和无效行的写入保护。
import ctypes
import torch
from validation import RESULTS,ROOT,load,run,reference
from validate_quant import load as qload,call

def main():
    torch.manual_seed(146)
    # All ordinary stages must leave padding and masked rows untouched.
    for stage in ('step00_two_kernel','step01_scalar_fused','step02_vector128','step03_row_alignment','step05_row_split','step06_model_variants'):
        lib,fn=load(stage)
        x=torch.randn((4,272),device='cuda',dtype=torch.bfloat16)[:,:256]
        raw=torch.full((4,144),42.,device='cuda',dtype=torch.bfloat16);y=raw[:,:128];s=torch.empty_like(y);valid=torch.tensor([1,0,1,0],device='cuda',dtype=torch.int32)
        rc=run(fn,x,y,s,valid=valid,split=4);assert rc==0;torch.cuda.synchronize()
        assert bool((raw[:,128:]==42).all()) and bool((y[~valid.bool()]==42).all())
        print(stage,'PADDING_PASS',flush=True)
    for stage in ('step07_fp8_quant','step08_four_stage_quant'):
        lib,fn=qload(stage);x=torch.randn((4,256),device='cuda',dtype=torch.float16)
        q=torch.full((4,128),16.,device='cuda',dtype=torch.float8_e4m3fn);scales=torch.full((1,4),42.,device='cuda');valid=torch.tensor([1,0,1,0],device='cuda',dtype=torch.int32)
        rc=call(fn,x,q,scales,128,True,valid=valid);assert rc==0;torch.cuda.synchronize()
        assert bool((q.float()[~valid.bool()]==16).all()) and bool((scales[:,~valid.bool()]==42).all())
        print(stage,'MASKED_QUANT_PASS',flush=True)
    print('EXTRA_CONTRACTS_PASS',flush=True)
if __name__=='__main__':main()
