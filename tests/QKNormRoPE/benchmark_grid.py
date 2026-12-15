# 扫描 QKNormRoPE 的网格顺序与 warp 配置，比较耗时并检查原地写回。
import ctypes,json
import torch
from validation import ROOT,RESULTS,case,load,check,invoke,timing,Args,Params

def main():
    torch.manual_seed(146);records=[];lib,fn=load('step5_grid_tuning');base,bfn=load('step0_split_five')
    for dtype in (torch.float16,torch.bfloat16):
        for m in (1,8,64,128,512,4096,16384):
            for grid in (0,1):
                for warps in (1,2,4,8):
                    a,p,t=case(m=m,hq=32,hk=8,dtype=dtype,grid=grid,warps=warps)
                    assert invoke(bfn,a,p,dtype)==0;torch.cuda.synchronize();expected=[t[key].clone() for key in ('qo','ko','vo')]
                    assert invoke(fn,a,p,dtype)==0;torch.cuda.synchronize()
                    for key,want in zip(('qo','ko','vo'),expected):assert torch.equal(t[key],want),f'{key} grid={grid} warps={warps}'
                    records.append({'dtype':str(dtype),'m':m,'d':128,'grid':grid,'warps':warps,**timing(fn,a,p,dtype)})
    # Original packed storage is allowed to be the output. All head elements
    # are loaded before any stores in the optimized warp/block implementation.
    for stage in ('step2_block_fused','step3_warp_head','step4_layout_cache','step5_grid_tuning','step7_variants'):
        lib,fn=load(stage)
        for dtype in (torch.float16,torch.bfloat16):
            for d in (64,128,256):
                a,p,t=case(m=7,d=d,dtype=dtype,layout=1,padded=True)
                original=t['input'].clone();expected=[v.clone() for v in __import__('validation').reference(p,t)]
                # For inplace QKV, use a one-token launch per packed row so the
                # output token stride equals the actual packed stride.
                for token in range(p.T):
                    one=Params.from_buffer_copy(p);one.T=1
                    row=t['input'][token*p.stride:];cs=t['cs'][token:token+1]
                    aa=Args.from_buffer_copy(a);aa.input=row.data_ptr();aa.cs=cs.data_ptr();aa.qo=row.data_ptr()+p.qoff*2;aa.ko=row.data_ptr()+p.koff*2;aa.vo=row.data_ptr()+p.voff*2
                    assert invoke(fn,aa,one,dtype)==0
                torch.cuda.synchronize()
                out=t['input'].as_strided((p.T,p.stride),(p.stride,1));q=out[:,p.qoff:p.qoff+p.Hq*d].reshape(p.T,p.Hq,d);k=out[:,p.koff:p.koff+p.Hk*d].reshape(p.T,p.Hk,d)
                torch.testing.assert_close(q,expected[0],rtol=.02 if dtype==torch.bfloat16 else .003,atol=.002);torch.testing.assert_close(k,expected[1],rtol=.02 if dtype==torch.bfloat16 else .003,atol=.002)
                gate=out[:,p.Hq*d:p.koff];orig=original.as_strided((p.T,p.stride),(p.stride,1));assert torch.equal(gate,orig[:,p.Hq*d:p.koff])
        print(stage,'INPLACE_GATE_PRESERVED',flush=True)
    (RESULTS/'grid-tuning.json').write_text(json.dumps(records,indent=2)+'\n');print('GRID_TUNING_PASS',len(records),flush=True)
if __name__=='__main__':main()
