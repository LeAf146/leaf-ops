# 输出 QKNormRoPE-attention 融合中的 Q 和点积诊断值，定位与参考结果的偏差。
import ctypes
import torch
from validation import ROOT,RESULTS,Args,Params,case,reference
lib=ctypes.CDLL(str(ROOT/'step9_attention_prologue/operator.so'));fn=lib.qkr_attention;fn.argtypes=[ctypes.c_int,Args,Params,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];fn.restype=ctypes.c_int
torch.manual_seed(146)
a,p,t=case(m=7,hq=4,hk=2,d=128,dtype=torch.float16,interleave=1,low=True,r=64)
q,k,v=reference(p,t);dot=torch.einsum('thd,shd->ths',q.float(),k.repeat_interleave(2,1).float());diag=torch.empty(dot.shape,device='cuda',dtype=dot.dtype);a.scratch=diag.data_ptr();out=torch.empty_like(q)
rc=fn(0,a,p,out.data_ptr(),2,torch.cuda.current_stream().cuda_stream);print('rc',rc);torch.cuda.synchronize()
print('expected dots',dot[0,0].tolist());print('computed dots',diag[0,0].tolist());print('max dot error',float((dot-diag).abs().max()));print('q',q[0,0,:8].tolist())
qdiag=torch.empty_like(q);a.scratch=qdiag.data_ptr();fn(0,a,p,out.data_ptr(),4,torch.cuda.current_stream().cuda_stream);torch.cuda.synchronize()
print('qdiagnostic maxdiff',float((qdiag-q).abs().max()))
for head in range(4):print('qdiag',head,qdiag[0,head,:8].tolist(),'expected',q[0,head,:8].tolist())
for head in range(4):print('head',head,'expected',dot[0,head].tolist(),'got',diag[0,head].tolist(),'max',float((dot[:,head]-diag[:,head]).abs().max()))
