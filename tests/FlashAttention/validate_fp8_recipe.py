# 验证 FP8 Hadamard 量化、V 布局转换及 Q/K 双侧旋转的 attention 等价性。
import ctypes,json
import torch
from validation import ROOT,RESULTS,reference,measure

def hadamard(x):
    result=x.float()*torch.where(torch.arange(x.shape[-1],device=x.device)%2!=0,-1.,1.)
    width=1;d=x.shape[-1]
    while width<d:
        shaped=result.reshape(*result.shape[:-1],-1,width*2);a=shaped[...,:width].clone();b=shaped[...,width:].clone();result=torch.cat((a+b,a-b),-1).reshape_as(result);width*=2
    return result/(d**.5)

def main():
    torch.manual_seed(146);lib=ctypes.CDLL(str(ROOT/'step6_hopper_fp8/operator.so'));fn=lib.fp8_hadamard;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*3+[ctypes.c_int]*3+[ctypes.c_void_p];fn.restype=ctypes.c_int;transpose=lib.fp8_v_layout;transpose.argtypes=[ctypes.c_void_p]*2+[ctypes.c_int]*3+[ctypes.c_void_p];transpose.restype=ctypes.c_int;records=[]
    for dtype in (torch.float16,torch.bfloat16):
        for d in (32,64,128,256):
            x=torch.randn((7,d),device='cuda',dtype=dtype);q=torch.empty((7,d),device='cuda',dtype=torch.float8_e4m3fn);scales=torch.empty(7,device='cuda')
            for rotation in (0,1):
                rc=fn(1 if dtype==torch.float16 else 2,x.data_ptr(),q.data_ptr(),scales.data_ptr(),7,d,rotation,torch.cuda.current_stream().cuda_stream);assert rc==0;torch.cuda.synchronize()
                want=hadamard(x) if rotation else x.float();scale=(want.abs().amax(-1)/448).clamp_min(1e-12);torch.testing.assert_close(scales,scale,rtol=1e-5,atol=1e-8)
                decoded=q.float()*scales[:,None];cos=float(torch.nn.functional.cosine_similarity(decoded.reshape(1,-1),want.reshape(1,-1)));assert cos>.999
                records.append({'dtype':str(dtype),'d':d,'rotation':rotation,'cosine':cos,'status':'PASS'})
            v=torch.randn((2,31,d),device='cuda').to(torch.float8_e4m3fn);vt=torch.empty((2,d,31),device='cuda',dtype=v.dtype);assert transpose(v.data_ptr(),vt.data_ptr(),31,d,2,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize();assert torch.equal(vt.view(torch.uint8),v.transpose(-1,-2).contiguous().view(torch.uint8))
    # End-to-end simulated FP8 attention tests the exact Q/K orthogonal identity
    # and the quantization recipe independently of the unavailable Hopper kernel.
    for d in (64,128):
        q=torch.randn((1,1,31,d),device='cuda',dtype=torch.bfloat16)*.5;k=torch.randn_like(q)*.5;v=torch.randn_like(q)
        qrot=hadamard(q);krot=hadamard(k);torch.testing.assert_close(qrot@krot.transpose(-1,-2),q.float()@k.float().transpose(-1,-2),rtol=1e-4,atol=1e-5)
        def quant(z):s=(z.abs().amax(-1,keepdim=True)/448).clamp_min(1e-12);return (z/s).to(torch.float8_e4m3fn).float()*s
        want=(q.float()@k.float().transpose(-1,-2)/(d**.5)).softmax(-1)@v.float();got=(quant(qrot)@quant(krot).transpose(-1,-2)/(d**.5)).softmax(-1)@v.float();cos=float(torch.nn.functional.cosine_similarity(got.reshape(1,-1),want.reshape(1,-1)));assert cos>.999
        records.append({'kind':'fp8_attention_recipe','d':d,'cosine':cos,'max_abs':float((got-want).abs().max()),'status':'PASS'})
    (RESULTS/'fp8-recipe-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('FP8_RECIPE_PASS',len(records))
if __name__=='__main__':main()
