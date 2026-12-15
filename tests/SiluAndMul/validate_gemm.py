# 验证 SiLUAndMul 的投影融合、权重交错布局及 MoE GEMM 结果。
import ctypes,json
from pathlib import Path
import torch
from validation import ROOT,RESULTS

def main():
    torch.manual_seed(146);records=[]
    for stage in ('step09_gemm_epilogue','step10_weight_interleave','step11_moe_gemm'):
        lib=ctypes.CDLL(str(ROOT/stage/'libsilu.so'));fn=lib.launch_gemm
        fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*8+[ctypes.c_float]*4+[ctypes.c_void_p];fn.restype=ctypes.c_int
        for dtype in (torch.bfloat16,torch.float16):
            for m,k,d in ((1,7,1),(8,33,17),(17,128,129),(32,256,128)):
                experts_count=3 if stage=='step11_moe_gemm' else 1
                a=torch.randn((m,k),device='cuda',dtype=dtype)*.2;w=torch.randn((experts_count,k,2*d),device='cuda',dtype=dtype)*.2
                expert=torch.arange(m,device='cuda',dtype=torch.int32)%experts_count;valid=torch.ones(m,device='cuda',dtype=torch.int32)
                valid[-1]=0 if m>1 else 1
                expected=torch.full((m,d),42.,device='cuda',dtype=dtype)
                for row in range(m):
                    if not valid[row]:continue
                    proj=(a[row].double()@w[int(expert[row])].double()).to(dtype)
                    act=(proj[:d].double()*torch.sigmoid(proj[:d].double())).to(dtype)
                    expected[row]=(act.double()*proj[d:].double()).to(dtype)
                used=w
                if stage=='step10_weight_interleave':
                    re=lib.reorder_weights;re.argtypes=[ctypes.c_void_p]*2+[ctypes.c_int]*3+[ctypes.c_void_p];re.restype=ctypes.c_int
                    used=torch.empty_like(w);rc=re(w.data_ptr(),used.data_ptr(),k,d,int(dtype==torch.float16),torch.cuda.current_stream().cuda_stream);assert rc==0
                    torch.cuda.synchronize();want_re=torch.stack((w[0,:,:d],w[0,:,d:]),dim=-1).reshape(k,2*d)
                    assert torch.equal(used[0],want_re)
                out=torch.full_like(expected,42.)
                rc=fn(a.data_ptr(),used.data_ptr(),out.data_ptr(),expert.data_ptr(),valid.data_ptr(),m,k,d,experts_count,int(dtype==torch.float16),0,1,1,1.702,0.,7.,1.,torch.cuda.current_stream().cuda_stream)
                assert rc==0,rc;torch.cuda.synchronize()
                torch.testing.assert_close(out,expected,rtol=.02 if dtype==torch.bfloat16 else .003,atol=2e-4)
                assert bool((out[~valid.bool()]==42).all())
                records.append({'stage':stage,'dtype':str(dtype),'m':m,'k':k,'d':d,'max_abs':float((out.float()-expected.float()).abs().max()),'status':'PASS'})
        print(stage,'GEMM_EPILOGUE_PASS',flush=True)
    (RESULTS/'gemm-validation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
