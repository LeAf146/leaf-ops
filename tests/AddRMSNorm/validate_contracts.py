# 验证 AddRMSNorm 的跨批量确定性及行填充保护契约。
import ctypes
from pathlib import Path
import torch
from validation import load,check_case,inputs,invoke
from validation import ROOT, RESULTS

def main():
    torch.manual_seed(146)
    # Explicitly compare identical row input across separately launched batch sizes.
    for source in sorted(ROOT.glob('step[0-4]*/librms.so')):
        lib,fn=load(source.parent.name)
        for dtype in (torch.float16,torch.bfloat16):
            x0=torch.randn(1,2048,device='cuda',dtype=dtype);r0=torch.randn_like(x0);w=torch.randn(2048,device='cuda',dtype=dtype)
            outputs=[]
            for m in (1,32,257):
                x=x0.repeat(m,1);r=r0.repeat(m,1);s=torch.empty(m,device='cuda')
                assert invoke(fn,x,r,w,s,policy=1)==0;torch.cuda.synchronize();outputs.append(x[0].clone())
            assert torch.equal(outputs[0],outputs[1]) and torch.equal(outputs[0],outputs[2])
            # Protect row padding with sentinels and include misaligned base addresses.
            m,h=3,127;rawx=torch.full((m,h+3),42.,device='cuda',dtype=dtype);rawr=torch.full((m,h+5),43.,device='cuda',dtype=dtype)
            x=rawx[:,:h];r=rawr[:,:h];w=torch.ones(h,device='cuda',dtype=dtype);s=torch.empty(m,device='cuda')
            assert invoke(fn,x,r,w,s)==0;torch.cuda.synchronize()
            assert bool((rawx[:,h:]==42).all()) and bool((rawr[:,h:]==43).all())
        print(source.parent.name,'CROSS_BATCH_DETERMINISM_PADDING_PASS',flush=True)
    print('DETERMINISM_PADDING_PASS',flush=True)
if __name__=='__main__':main()
