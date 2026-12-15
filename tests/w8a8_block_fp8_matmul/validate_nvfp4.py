# 验证 NVFP4 两级缩放、打包编码和反量化结果，并记录量化误差与耗时。
import ctypes,json
import torch
from validation import ROOT,RESULTS,timing

def main():
    torch.manual_seed(137);lib=ctypes.CDLL(str(ROOT/'step07_nvfp4/build/operator.so'));q=lib.quant_nvfp4;q.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_int]*3+[ctypes.c_void_p];q.restype=ctypes.c_int;dq=lib.dequant_nvfp4;dq.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*2+[ctypes.c_void_p];dq.restype=ctypes.c_int;records=[]
    for dtype in (torch.bfloat16,torch.float16):
        for rows,k in ((1,1),(7,17),(17,129),(31,257),(128,1024)):
            kp=(k+15)//16*16;x=torch.randn((rows,k),device='cuda',dtype=dtype);packed=torch.empty((rows,kp//2),device='cuda',dtype=torch.uint8);block=torch.empty((rows,kp//16),device='cuda',dtype=torch.float8_e4m3fn);glob=torch.empty(1,device='cuda');out=torch.empty((rows,kp),device='cuda')
            def call():
                rc=q(int(dtype==torch.float16),x.data_ptr(),packed.data_ptr(),block.data_ptr(),glob.data_ptr(),rows,k,kp,torch.cuda.current_stream().cuda_stream)
                if rc:raise RuntimeError(rc)
            call();torch.cuda.synchronize();assert dq(packed.data_ptr(),block.data_ptr(),glob.data_ptr(),out.data_ptr(),rows,kp,torch.cuda.current_stream().cuda_stream)==0;torch.cuda.synchronize()
            wantglobal=(x.float().abs().max()/(6*448)).clamp_min(1e-12);torch.testing.assert_close(glob[0],wantglobal,rtol=1e-6,atol=1e-12)
            padded=torch.nn.functional.pad(x.float(),(0,kp-k));bs=(padded.reshape(rows,-1,16).abs().amax(-1)/(6*glob)).clamp_min(.001953125).to(torch.float8_e4m3fn);torch.testing.assert_close(block.float(),bs.float(),rtol=.125,atol=.001953125)
            codes=torch.stack((packed&15,packed>>4),-1).reshape(rows,kp);table=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],device='cuda');decoded=table[codes.long()]*block.float().repeat_interleave(16,1)*glob
            torch.testing.assert_close(out,decoded,rtol=0,atol=0)
            normalized=padded/(block.float().repeat_interleave(16,1)*glob);dist=(normalized[...,None]-table).abs();best=dist.min(-1).values;chosen=(normalized-table[codes.long()]).abs();torch.testing.assert_close(chosen,best,rtol=1e-6,atol=1e-6)
            cos=float(torch.nn.functional.cosine_similarity(out.reshape(1,-1),padded.reshape(1,-1)));assert cos>.98
            records.append({'dtype':str(dtype),'rows':rows,'K':k,'cosine':cos,'max_abs':float((out-padded).abs().max()),'bytes_values':packed.numel(),'bytes_blockscale':block.numel(),'bytes_tensor_scale':4,**timing(call),'status':'PASS_NVFP4_RECIPE'})
    (RESULTS/'nvfp4-validation.json').write_text(json.dumps(records,indent=2)+'\n');print('NVFP4_PACK_RECIPE_PASS',len(records))
if __name__=='__main__':main()
