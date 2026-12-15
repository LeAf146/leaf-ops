# 验证 QKNormRoPE 分页 KV cache 对无效页与槽位的跳过及未写区域保护。
import torch,json
from validation import ROOT,RESULTS,case,load,invoke,reference

def main():
    torch.manual_seed(146);records=[]
    for stage in ('step0_split_five','step1_merged_two','step2_block_fused','step3_warp_head','step4_layout_cache','step5_grid_tuning','step7_variants'):
        lib,fn=load(stage)
        a,p,t=case(m=7,dtype=torch.bfloat16,paged=True);t['cache_pos'][1]=-1;t['block_table'][0,0]=-1
        k0=t['ko'].clone();v0=t['vo'].clone();q,k,v=reference(p,t)
        assert invoke(fn,a,p,torch.bfloat16)==0;torch.cuda.synchronize()
        written=torch.zeros((p.num_pages,p.block_size),device='cuda',dtype=torch.bool)
        for token in range(p.T):
            cp=int(t['cache_pos'][token]);seq=int(t['seq'][token]);page=int(t['block_table'][seq,cp//p.block_size]) if cp>=0 else -1
            if cp>=0 and page>=0:
                written[page,cp%p.block_size]=True
                torch.testing.assert_close(t['ko'][page,cp%p.block_size],k[token],rtol=.02,atol=.003)
        assert torch.equal(t['ko'][~written],k0[~written]) and torch.equal(t['vo'][~written],v0[~written])
        records.append({'stage':stage,'status':'INVALID_SLOT_SKIP_PASS'})
    (RESULTS/'invalid-cache.json').write_text(json.dumps(records,indent=2)+'\n');print('INVALID_PAGE_SLOT_PASS',len(records))
if __name__=='__main__':main()
