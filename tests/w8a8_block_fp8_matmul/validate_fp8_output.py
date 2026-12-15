# 验证 GEMM 融合 bias 与 FP8 输出量化的数值、固定种子随机舍入及填充保护。
import ctypes,json
import torch
from validation import ROOT,RESULTS,prepare,reference,timing

def main():
    torch.manual_seed(137);lib=ctypes.CDLL(str(ROOT/'step16_fp8_output_bias_stochastic/build/operator.so'));fn=lib.fp8_gemm_quant
    fn.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*9+[ctypes.c_uint,ctypes.c_void_p];fn.restype=ctypes.c_int;records=[]
    for m,n,k in ((1,1,1),(7,17,33),(17,129,257),(8,576,1024),(128,1024,1024)):
        x=prepare(m,n,k,2,torch.bfloat16,pow2=False);want=reference(x).float();bias=torch.randn(n,device='cuda')*.2;want+=bias;out=torch.empty((m,x['np']),device='cuda',dtype=torch.float8_e4m3fn);ld=(m+3)//4*4;scale=torch.zeros(((n+127)//128,ld),device='cuda')
        for stochastic in (0,1):
            def call():
                rc=fn(x['a'].data_ptr(),x['b'].data_ptr(),x['sa'].data_ptr(),x['sb'].data_ptr(),out.data_ptr(),scale.data_ptr(),bias.data_ptr(),m,n,k,x['kp'],x['np'],x['ald'],x['bld'],ld,stochastic,41,torch.cuda.current_stream().cuda_stream)
                if rc:raise RuntimeError(rc)
            call();torch.cuda.synchronize();decoded=out.float()*scale[:,:m].t().repeat_interleave(128,1);got=decoded[:,:n];cos=float(torch.nn.functional.cosine_similarity(got.reshape(1,-1),want.reshape(1,-1)));assert cos>=.999,cos
            saved=out.view(torch.uint8).clone();call();torch.cuda.synchronize();assert torch.equal(saved,out.view(torch.uint8));assert bool((out.float()[:,n:]==0).all())
            records.append({'M':m,'N':n,'K':k,'stochastic':stochastic,'cosine':cos,'max_abs':float((got-want).abs().max()),'seed_bitexact':True,**timing(call),'status':'PASS'})
    (RESULTS/'fp8-output-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('FP8_OUTPUT_BIAS_STOCHASTIC_PASS',len(records))
if __name__=='__main__':main()
