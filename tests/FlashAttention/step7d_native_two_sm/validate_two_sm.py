import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
# 验证普通 attention 到 MLA 的打包等价性，并在 SM100 上验证原生双 SM 实现。
import ctypes,json
import torch
from validation import ROOT,RESULTS,reference,measure

def validate_packing():
    lib=ctypes.CDLL(str(ROOT/'step7d_native_two_sm/packing-sm89.so'));pack=lib.pack_regular_mha;pack.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*5+[ctypes.c_void_p];pack.restype=ctypes.c_int
    records=[]
    for M,N,D in ((1,1,64),(7,17,128),(131,129,256)):
        q=torch.randn((M,D),device='cuda',dtype=torch.float16);k=torch.randn((N,D),device='cuda',dtype=q.dtype);v=torch.randn_like(k);pq=torch.empty((128,576),device='cuda',dtype=q.dtype);pc=torch.empty((N,576),device='cuda',dtype=q.dtype)
        for first,repeat in ((0,0),(M-1,1)):
            assert pack(q.data_ptr(),k.data_ptr(),v.data_ptr(),pq.data_ptr(),pc.data_ptr(),M,N,D,first,repeat,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
            count=1 if repeat else min(128,M-first)
            torch.testing.assert_close(pc[:,:D],k,rtol=0,atol=0);torch.testing.assert_close(pc[:,D:2*D],v,rtol=0,atol=0)
            expected=q[first].expand(count,D) if repeat else q[first:first+count]
            assert torch.equal(pq[:count,:D],expected)
            logits=pq[:count,:512].float()@pc[:,:512].float().t()/(D**.5)
            want=expected.float()@k.float().t()/(D**.5);torch.testing.assert_close(logits,want,rtol=1e-4,atol=1e-5)
            latentout=logits.softmax(-1)@pc[:,:512].float();wantout=want.softmax(-1)@v.float();torch.testing.assert_close(latentout[:,D:2*D],wantout,rtol=1e-4,atol=1e-5)
            records.append({'M':M,'N':N,'D':D,'first':first,'repeat':repeat,'status':'EMBEDDING_EQUIVALENT'})
    (RESULTS/'two-sm-embedding-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('TWO_SM_EMBEDDING_PASS',len(records))

def validate_native():
    if torch.cuda.get_device_capability()[0]!=10:print('NATIVE_TWO_SM_NOT_EXECUTED: requires SM100');return
    lib=ctypes.CDLL(str(ROOT/'step7d_native_two_sm/regular-sm100a.so'));fn=lib.native_two_sm_regular;fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*7+[ctypes.c_void_p];fn.restype=ctypes.c_int
    records=[]
    for B,H,Hk,M,N,D in ((1,2,1,7,17,64),(1,4,2,129,131,128),(1,2,2,31,7,256)):
        for causal in (0,1):
            q=torch.randn((B,H,M,D),device='cuda',dtype=torch.float16)*.5;k=torch.randn((B,Hk,N,D),device='cuda',dtype=q.dtype)*.5;v=torch.randn_like(k);out=torch.empty_like(q);ql=torch.full((B,),M,device='cuda',dtype=torch.int32);kl=torch.full((B,),N,device='cuda',dtype=torch.int32)
            def call():
                rc=fn(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),B,H,Hk,M,N,D,causal,torch.cuda.current_stream().cuda_stream)
                if rc:raise RuntimeError(rc)
            call();torch.cuda.synchronize();want=reference(q,k,v,ql,kl,causal);torch.testing.assert_close(out.float(),want,rtol=.02,atol=.004)
            # Wrapper uses dynamic workspaces and descriptor setup: wall/event
            # measurement captures the full call instead of invalid CUDA Graph.
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();call();b.record();b.synchronize()
            records.append({'B':B,'H':H,'Hk':Hk,'M':M,'N':N,'D':D,'causal':causal,'ms':a.elapsed_time(b),'status':'NATIVE_GPU_PASS'})
    (RESULTS/'two-sm-native-validation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':
    torch.manual_seed(146);validate_packing();validate_native()
