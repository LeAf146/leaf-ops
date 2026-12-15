import torch

def pipeline(x,qw,kw,cs,hq,hk,d,rotary,interleave=False):
    q=x[:,:hq*d].reshape(-1,hq,d);k=x[:,hq*d:(hq+hk)*d].reshape(-1,hk,d)
    outputs=[]
    for value,weight in ((q,qw),(k,kw)):
        norm=(value.float()*torch.rsqrt(value.float().square().mean(-1,keepdim=True)+1e-6)*weight.float()).to(value.dtype)
        if rotary:
            j=torch.arange(rotary,device=value.device);pair=j//2 if interleave else j%(rotary//2);partner=j^1 if interleave else torch.where(j<rotary//2,j+rotary//2,j-rotary//2)
            sign=torch.where((j%2==0) if interleave else (j<rotary//2),-1.,1.)
            rotated=(norm[:,:,:rotary].float()*cs[:,None,pair,0]+sign*norm[:,:,partner].float()*cs[:,None,pair,1]).to(value.dtype)
            outputs.append(torch.cat((rotated,norm[:,:,rotary:]),-1))
        else:outputs.append(norm)
    return tuple(outputs)

def build():
    torch._inductor.config.compile_threads=1
    torch._inductor.config.emulate_precision_casts=True
    return torch.compile(pipeline,fullgraph=True,dynamic=True)
