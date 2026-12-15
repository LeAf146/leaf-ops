# 验证 attention 的空序列、长 KV、尾块及共享内存容量拒绝等边界行为。
import ctypes,json
import torch
from validation import ROOT,RESULTS,load,invoke,reference,measure
from validate_partial_exp import Args

def main():
    torch.manual_seed(146);records=[]
    for stage in ('step0_materialized','step1_shared_allkv','step2_online','step3_async_double','step4_nonmatmul','step4c_register_p_mma','step4d_register_p_async'):
        special=stage.startswith(('step4c','step4d'))
        if special:
            lib=ctypes.CDLL(str(ROOT/stage/'operator.so'));fn=lib.register_p_attention;fn.argtypes=[ctypes.c_int,Args,ctypes.c_void_p];fn.restype=ctypes.c_int
        else:lib,fn=load(stage)
        for dtype in (torch.float16,torch.bfloat16):
            for M,N in ((0,17),(7,0),(1,8192),(129,257),(1,1)):
                D=64;q=torch.randn((1,2,M,D),device='cuda',dtype=dtype)*.5;k=torch.randn((1,1,N,D),device='cuda',dtype=dtype)*.5;v=torch.randn_like(k);out=torch.empty(q.shape,device='cuda');ql=torch.tensor([M],device='cuda',dtype=torch.int32);kl=torch.tensor([N],device='cuda',dtype=torch.int32);s=torch.empty((1,2,M,N),device='cuda');p=torch.empty_like(s)
                a=Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),ql.data_ptr(),kl.data_ptr(),1,2,1,M,N,D,1,D**-.5)
                def call():return fn(1 if dtype==torch.float16 else 2,a,torch.cuda.current_stream().cuda_stream) if special else invoke(fn,q,k,v,out,ql,kl,True,s,p)
                rc=call()
                if stage=='step1_shared_allkv' and rc==-2:
                    records.append({'stage':stage,'M':M,'N':N,'dtype':str(dtype),'status':'CAPACITY_REJECTED'});continue
                assert rc==0,(stage,M,N,rc);torch.cuda.synchronize()
                want=reference(q,k,v,ql,kl,True)
                torch.testing.assert_close(out,want,rtol=.015 if dtype==torch.bfloat16 else .003,atol=.004 if dtype==torch.bfloat16 else .0006)
                rec={'stage':stage,'M':M,'N':N,'dtype':str(dtype),'status':'PASS'}
                if M and N:rec.update(measure(call))
                records.append(rec)
        print(stage,'EDGE_PASS',flush=True)
    (RESULTS/'edge-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('ATTENTION_EDGE_PASS',len(records))
if __name__=='__main__':main()
