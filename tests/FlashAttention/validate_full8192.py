# 逐元素验证完整 8192×8192 因果 attention，并比较各实现的 CUDA Graph 耗时。
import ctypes,json
import torch
from validation import ROOT,RESULTS,load,invoke
from validate_partial_exp import Args

def measured(call):
    call();torch.cuda.synchronize();g=torch.cuda.CUDAGraph();a=torch.cuda.Event(enable_timing=True,external=True);b=torch.cuda.Event(enable_timing=True,external=True)
    with torch.cuda.graph(g):a.record();call();b.record()
    times=[]
    for i in range(8):
        g.replay();b.synchronize()
        if i>=3:times.append(a.elapsed_time(b))
    return {'median_ms':float(torch.tensor(times).median()),'samples_ms':times,'warmup':3,'samples':5}

def main():
    torch.manual_seed(146);records=[]
    for dtype in (torch.float16,torch.bfloat16):
        M=N=8192;D=128
        q=torch.randn((1,1,M,D),device='cuda',dtype=dtype)*.5;k=torch.randn((1,1,N,D),device='cuda',dtype=dtype)*.5;v=torch.randn_like(k)
        # Blocked FP32 reference avoids a second full N*N score tensor while
        # checking every output element; reference work is never timed.
        want=torch.empty((1,1,M,D),device='cuda')
        for start in range(0,M,128):
            scores=q[:,:,start:start+128].float()@k.float().transpose(-1,-2)/(D**.5)
            scores.masked_fill_(torch.arange(N,device='cuda')[None,:]>torch.arange(start,min(start+128,M),device='cuda')[:,None],-float('inf'))
            want[:,:,start:start+128]=scores.softmax(-1)@v.float()
        out=torch.empty_like(want);acc=torch.empty_like(out);halfout=torch.empty(q.shape,device='cuda',dtype=dtype);ql=torch.tensor([M],device='cuda',dtype=torch.int32);kl=torch.tensor([N],device='cuda',dtype=torch.int32)
        s=torch.empty((1,1,M,N),device='cuda');p=torch.empty_like(s)
        a=Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),ql.data_ptr(),kl.data_ptr(),1,1,1,M,N,D,1,D**-.5)
        for stage in ('step0_materialized','step2_online','step3_async_double','step4_nonmatmul','step4b_tensor_mma','step4c_register_p_mma','step4d_register_p_async'):
            special=stage in ('step4c_register_p_mma','step4d_register_p_async')
            if special:
                lib=ctypes.CDLL(str(ROOT/stage/'operator.so'));fn=lib.register_p_attention;fn.argtypes=[ctypes.c_int,Args,ctypes.c_void_p];fn.restype=ctypes.c_int
                def call():return fn(1 if dtype==torch.float16 else 2,a,torch.cuda.current_stream().cuda_stream)
            elif stage=='step4b_tensor_mma':
                lib=ctypes.CDLL(str(ROOT/stage/'operator.so'));fn=lib.tensor_attention;fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5+[ctypes.c_int]*7+[ctypes.c_void_p];fn.restype=ctypes.c_int
                def call():return fn(1 if dtype==torch.float16 else 2,q.data_ptr(),k.data_ptr(),v.data_ptr(),halfout.data_ptr(),acc.data_ptr(),1,1,1,M,N,D,1,torch.cuda.current_stream().cuda_stream)
            else:
                lib,fn=load(stage)
                def call():return invoke(fn,q,k,v,out,ql,kl,True,s,p)
            assert call()==0;torch.cuda.synchronize();result=halfout.float() if stage=='step4b_tensor_mma' else out
            torch.testing.assert_close(result,want,rtol=.02 if dtype==torch.bfloat16 else .004,atol=.004 if dtype==torch.bfloat16 else .0008)
            record={'stage':stage,'dtype':str(dtype),'M':M,'N':N,'D':D,'max_abs':float((result-want).abs().max()),**measured(call),'status':'PASS'};records.append(record);print('FULL_8192_PASS',stage,dtype,record['median_ms'],flush=True)
        (RESULTS/'full8192-validation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
