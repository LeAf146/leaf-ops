# 验证并计时 QKNormRoPE 与上游投影、下游 attention 的融合方案。
import ctypes,json
import torch
from validation import ROOT,RESULTS,Args,Params,case,reference,check,invoke,load

def measure(fn):
    fn();torch.cuda.synchronize();g=torch.cuda.CUDAGraph();a=torch.cuda.Event(enable_timing=True,external=True);b=torch.cuda.Event(enable_timing=True,external=True)
    with torch.cuda.graph(g):a.record();fn();b.record()
    times=[]
    for i in range(15):
        g.replay();b.synchronize()
        if i>=5:times.append(a.elapsed_time(b))
    return {'median_ms':float(torch.tensor(times).median()),'samples_ms':times}

def main():
    torch.manual_seed(146);records=[]
    lib=ctypes.CDLL(str(ROOT/'step8_projection_epilogue/operator.so'));fn=lib.qkr_project
    fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,Args,Params,ctypes.c_void_p];fn.restype=ctypes.c_int
    base,bfn=load('step3_warp_head')
    for dtype in (torch.float16,torch.bfloat16):
        for m,kdim,d,layout,interleave,paged in ((1,7,64,0,0,False),(8,33,128,1,1,False),(17,128,256,0,0,True)):
            a,p,t=case(m=m,d=d,dtype=dtype,layout=layout,interleave=interleave,r=d//2,paged=paged)
            projected_input=torch.randn((m,kdim),device='cuda',dtype=dtype)*.2;weights=torch.randn((kdim,p.stride),device='cuda',dtype=dtype)*.2
            materialized=(projected_input.double()@weights.double()).to(dtype);t['input']=materialized.reshape(-1);a.input=t['input'].data_ptr()
            check(bfn,a,p,t,dtype);expected=[t[key].clone() for key in ('qo','ko','vo')]
            def fused():
                rc=fn(int(dtype==torch.bfloat16),projected_input.data_ptr(),weights.data_ptr(),kdim,p.stride,a,p,torch.cuda.current_stream().cuda_stream)
                if rc:raise RuntimeError(rc)
            fused();torch.cuda.synchronize()
            for key,want in zip(('qo','ko','vo'),expected):torch.testing.assert_close(t[key].float(),want.float(),rtol=.03 if dtype==torch.bfloat16 else .005,atol=.002)
            def split():
                t['input'].reshape(m,p.stride).copy_(projected_input@weights);rc=invoke(bfn,a,p,dtype)
                if rc:raise RuntimeError(rc)
            records.append({'kind':'projection','dtype':str(dtype),'m':m,'kdim':kdim,'d':d,'layout':layout,'paged':paged,'fused':measure(fused),'unfused_torch_gemm':measure(split),'status':'PASS'})
    lib=ctypes.CDLL(str(ROOT/'step9_attention_prologue/operator.so'));fn=lib.qkr_attention
    fn.argtypes=[ctypes.c_int,Args,Params,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];fn.restype=ctypes.c_int
    for dtype in (torch.float16,torch.bfloat16):
        for tokens,d,interleave in ((1,64,0),(7,128,1),(17,256,0),(31,64,1)):
            for causal in (0,1):
                a,p,t=case(m=tokens,hq=4,hk=2,d=d,dtype=dtype,interleave=interleave,low=True,r=d//2)
                q,k,v=reference(p,t);k=k.repeat_interleave(2,1);v=v.repeat_interleave(2,1)
                scores=torch.einsum('thd,shd->hts',q.float(),k.float())/(d**.5)
                if causal:scores.masked_fill_(torch.ones((tokens,tokens),device='cuda',dtype=torch.bool).triu(1),float('-inf'))
                expected=torch.einsum('hts,shd->thd',scores.softmax(-1),v.float()).to(dtype);out=torch.empty(expected.shape,device='cuda',dtype=dtype)
                def fused():
                    rc=fn(int(dtype==torch.bfloat16),a,p,out.data_ptr(),causal,torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                fused();torch.cuda.synchronize();torch.testing.assert_close(out,expected,rtol=.03 if dtype==torch.bfloat16 else .006,atol=.003)
                def split():
                    rc=invoke(bfn,a,p,dtype)
                    if rc:raise RuntimeError(rc)
                    kk=t['ko'].repeat_interleave(2,1);vv=t['vo'].repeat_interleave(2,1);ss=torch.einsum('thd,shd->hts',t['qo'].float(),kk.float())/(d**.5)
                    if causal:ss.masked_fill_(torch.ones((tokens,tokens),device='cuda',dtype=torch.bool).triu(1),float('-inf'))
                    out.copy_(torch.einsum('hts,shd->thd',ss.softmax(-1),vv.float()))
                records.append({'kind':'attention','dtype':str(dtype),'tokens':tokens,'d':d,'causal':causal,'fused':measure(fused),'unfused_torch_attention':measure(split),'max_abs':float((out.float()-expected.float()).abs().max()),'status':'PASS'})
    (RESULTS/'fusion-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('QKR_FUSION_PASS',len(records),flush=True)
if __name__=='__main__':main()
