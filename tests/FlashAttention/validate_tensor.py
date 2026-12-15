# 验证 Tensor Core attention 的数值、因果支持范围及不同形状的耗时。
import ctypes,json
import torch
from validation import ROOT,RESULTS,reference,measure

def main():
    torch.manual_seed(146);lib=ctypes.CDLL(str(ROOT/'step4b_tensor_mma/operator.so'));fn=lib.tensor_attention;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5+[ctypes.c_int]*7+[ctypes.c_void_p];fn.restype=ctypes.c_int;records=[]
    for dtype in (torch.float16,torch.bfloat16):
        for B,H,Hk,M,N,D in ((1,1,1,1,1,64),(1,4,2,17,31,64),(2,4,1,127,129,128),(1,2,2,31,17,256),(1,1,1,1000,1000,64)):
            for causal in (0,1):
                q=torch.randn((B,H,M,D),device='cuda',dtype=dtype)*.5;k=torch.randn((B,Hk,N,D),device='cuda',dtype=dtype)*.5;v=torch.randn_like(k);out=torch.empty((B,H,M,D),device='cuda',dtype=dtype);acc=torch.zeros((B,H,M,D),device='cuda');ql=torch.full((B,),M,device='cuda',dtype=torch.int32);kl=torch.full((B,),N,device='cuda',dtype=torch.int32);want=reference(q,k,v,ql,kl,causal)
                def call():
                    rc=fn((1 if dtype==torch.float16 else 2),q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),acc.data_ptr(),B,H,Hk,M,N,D,causal,torch.cuda.current_stream().cuda_stream)
                    if rc:raise RuntimeError(rc)
                if causal and M>N:
                    rc=fn((1 if dtype==torch.float16 else 2),q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),acc.data_ptr(),B,H,Hk,M,N,D,causal,torch.cuda.current_stream().cuda_stream)
                    assert rc==801;records.append({'dtype':str(dtype),'M':M,'N':N,'D':D,'causal':causal,'status':'UNSUPPORTED_NEGATIVE_DIAGONAL'});continue
                call();torch.cuda.synchronize();torch.testing.assert_close(out.float(),want,rtol=.03 if dtype==torch.bfloat16 else .006,atol=.005 if dtype==torch.bfloat16 else .001)
                records.append({'dtype':str(dtype),'B':B,'H':H,'Hk':Hk,'M':M,'N':N,'D':D,'causal':causal,'max_abs':float((out.float()-want).abs().max()),**measure(call),'status':'PASS'})
    (RESULTS/'tensor-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('TENSOR_MMA_ATTENTION_PASS',len(records),flush=True)
if __name__=='__main__':main()
