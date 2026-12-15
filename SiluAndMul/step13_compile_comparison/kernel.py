import torch

def silu_mul(x):
    d=x.shape[-1]//2
    # Explicit intermediate dtype establishes the PyTorch split reference contract.
    return torch.nn.functional.silu(x[...,:d])*x[...,d:]

def build():
    torch._inductor.config.compile_threads=1
    return torch.compile(silu_mul,fullgraph=True,dynamic=True)
