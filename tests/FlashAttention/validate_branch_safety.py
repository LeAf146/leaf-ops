# 为 attention 反向与 split-K 分支构造安全检查用例并记录执行状态。
import ctypes,json
import torch
from validation import ROOT,RESULTS
from validate_partial_exp import Args

def main():
    records=[]
    for stage in ('step8a_backward_atomic','step8b_backward_pairkeys','step8c_backward_deterministic','step7c_twocta_deterministic'):
        lib=ctypes.CDLL(str(ROOT/stage/'operator.so'))
        if stage.startswith('step8'):
            fn=lib.attention_backward;fn.argtypes=[ctypes.c_int,Args]+[ctypes.c_void_p]*7;fn.restype=ctypes.c_int
        else:
            fn=lib.split_attention;fn.argtypes=[ctypes.c_int,Args,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p];fn.restype=ctypes.c_int
        for dtype in (torch.float16,torch.bfloat16):
            q=torch.zeros((1,2,7,32),device='cuda',dtype=dtype);k=torch.zeros((1,1,17,32),device='cuda',dtype=dtype);v=torch.zeros_like(k);out=torch.zeros(q.shape,device='cuda',dtype=torch.float32);ql=torch.tensor([7],device='cuda',dtype=torch.int32);kl=torch.tensor([17],device='cuda',dtype=torch.int32);a=Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),ql.data_ptr(),kl.data_ptr(),1,2,1,7,17,32,1,32**-.5)
            if stage.startswith('step8'):
                prob=torch.zeros((1,2,7,17),device='cuda');go=torch.ones(q.shape,device='cuda');ds=torch.empty_like(prob);dq=torch.empty(q.shape,device='cuda');dk=torch.empty(k.shape,device='cuda');dv=torch.empty(v.shape,device='cuda')
                rc=fn(1 if dtype==torch.float16 else 2,a,prob.data_ptr(),go.data_ptr(),ds.data_ptr(),dq.data_ptr(),dk.data_ptr(),dv.data_ptr(),torch.cuda.current_stream().cuda_stream)
            else:
                parts=torch.empty((1,2,7,2,32),device='cuda');stats=torch.empty((1,2,7,2,2),device='cuda');rc=fn(1 if dtype==torch.float16 else 2,a,parts.data_ptr(),stats.data_ptr(),torch.cuda.current_stream().cuda_stream)
            assert rc==0,rc;torch.cuda.synchronize();records.append({'stage':stage,'dtype':str(dtype),'status':'PASS'})
    (RESULTS/'branch-safety.json').write_text(json.dumps(records,indent=2)+'\n');print('BRANCH_SAFETY_PASS',len(records))
if __name__=='__main__':main()
