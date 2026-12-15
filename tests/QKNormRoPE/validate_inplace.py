# 验证 QKNormRoPE 原地写回的数值结果及输入布局间隙保护。
import json
import torch
from validation import ROOT,RESULTS,load,case,invoke,reference

def main():
    torch.manual_seed(146);records=[]
    for stage in ('step0_split_five','step1_merged_two','step2_block_fused','step3_warp_head','step4_layout_cache','step5_grid_tuning','step7_variants'):
        lib,fn=load(stage)
        for dtype in (torch.float16,torch.bfloat16):
            for d in (64,128,256):
                for layout in (0,1):
                    a,p,t=case(m=7,d=d,dtype=dtype,layout=layout,padded=True,offset=1)
                    q,k,v=reference(p,t);orig=t['input'].clone();p.paged=2;p.q_head_major=2;a.qo=a.input;a.ko=a.input;a.vo=a.input
                    assert invoke(fn,a,p,dtype)==0;torch.cuda.synchronize()
                    rows=t['input'].as_strided((p.T,p.stride),(p.stride,1));qr=rows[:,p.qoff:p.qoff+p.Hq*d].reshape_as(q);kr=rows[:,p.koff:p.koff+p.Hk*d].reshape_as(k);vr=rows[:,p.voff:p.voff+p.Hk*d].reshape_as(v)
                    torch.testing.assert_close(qr,q,rtol=.02 if dtype==torch.bfloat16 else .003,atol=.003);torch.testing.assert_close(kr,k,rtol=.02 if dtype==torch.bfloat16 else .003,atol=.003);assert torch.equal(vr,v)
                    before=orig.as_strided((p.T,p.stride),(p.stride,1))
                    assert torch.equal(rows[:,p.Hq*d:p.koff],before[:,p.Hq*d:p.koff])
                    assert torch.equal(rows[:,p.voff+p.Hk*d:],before[:,p.voff+p.Hk*d:])
                    records.append({'stage':stage,'dtype':str(dtype),'d':d,'layout':layout,'status':'PASS'})
        print(stage,'BATCH_PACKED_INPLACE_PASS',flush=True)
    (RESULTS/'inplace-validation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
