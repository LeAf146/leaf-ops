# 在 Hopper SM90 上验证 Hadamard 量化与原生带缩放 FP8 WGMMA attention 的完整链路。
import ctypes,json
import torch
from validation import ROOT,RESULTS,reference
from validate_fp8_recipe import hadamard

def main():
    if torch.cuda.get_device_capability()[0]!=9:
        print('FP8_SCALED_WGMMA_NOT_EXECUTED: requires SM90 Hopper');return
    torch.manual_seed(146)
    recipe=ctypes.CDLL(str(ROOT/'step6_hopper_fp8/recipe-sm90a.so'));native=recipe.fp8_recipe_native;native.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*7+[ctypes.c_void_p];native.restype=ctypes.c_int
    transform=ctypes.CDLL(str(ROOT/'step6_hopper_fp8/operator.so')).fp8_hadamard;transform.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*3+[ctypes.c_int]*3+[ctypes.c_void_p];transform.restype=ctypes.c_int
    records=[]
    for B,H,Hk,M,N in ((1,2,1,128,128),(1,4,2,128,256),(1,2,2,256,128)):
        for causal in (0,1):
            D=128;q=torch.randn((B,H,M,D),device='cuda',dtype=torch.float16)*.5;k=torch.randn((B,Hk,N,D),device='cuda',dtype=q.dtype)*.5;v=torch.randn_like(k)
            q8=torch.empty(q.shape,device='cuda',dtype=torch.float8_e4m3fn);k8=torch.empty(k.shape,device='cuda',dtype=torch.float8_e4m3fn);qs=torch.empty((B,H,M),device='cuda');ks=torch.empty((B,Hk,N),device='cuda');out=torch.empty(q.shape,device='cuda')
            stream=torch.cuda.current_stream().cuda_stream
            assert transform(1,q.data_ptr(),q8.data_ptr(),qs.data_ptr(),B*H*M,D,1,stream)==0
            assert transform(1,k.data_ptr(),k8.data_ptr(),ks.data_ptr(),B*Hk*N,D,1,stream)==0
            torch.cuda.synchronize()
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
            rc=native(q8.data_ptr(),k8.data_ptr(),v.data_ptr(),qs.data_ptr(),ks.data_ptr(),out.data_ptr(),B,H,Hk,M,N,D,causal,stream)
            # The native interface is B,H,Hk,M,N,D,causal: 7 integer dimensions.
            assert rc==0,rc;end.record();end.synchronize()
            ql=torch.full((B,),M,device='cuda',dtype=torch.int32);kl=torch.full((B,),N,device='cuda',dtype=torch.int32);want=reference(q,k,v,ql,kl,causal)
            cosine=float(torch.nn.functional.cosine_similarity(out.reshape(1,-1),want.reshape(1,-1)));assert cosine>=.999,cosine
            records.append({'B':B,'H':H,'Hk':Hk,'M':M,'N':N,'D':D,'causal':causal,'cosine':cosine,'max_abs':float((out-want).abs().max()),'native_call_ms':start.elapsed_time(end),'status':'NATIVE_GPU_PASS'})
    (RESULTS/'fp8-native-validation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
