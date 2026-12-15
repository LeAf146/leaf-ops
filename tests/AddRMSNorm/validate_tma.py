"""Run on Hopper only. SM89 exits with an explicit unexecuted status."""
import json
import torch
from validation import inputs,reference,load,invoke,benchmark,ROOT,RESULTS

def main():
    if torch.cuda.get_device_capability()[0]!=9:
        print('TMA_NOT_EXECUTED: requires SM90 Hopper; current GPU is',torch.cuda.get_device_name())
        return
    torch.manual_seed(146);lib,fn=load('step5_tma_pipeline');records=[]
    for dtype in (torch.bfloat16,torch.float16):
        for m in (1,32,1024,8192,65536):
            for h in (2048,4096,7168,16384):
                x,r,w,s=inputs(m,h,dtype);want,rr=reference(x,r,w)
                rc=invoke(fn,x,r,w,s);assert rc==0,rc
                torch.cuda.synchronize();assert torch.equal(r,rr)
                torch.testing.assert_close(x,want,rtol=.009 if dtype==torch.bfloat16 else .0015,atol=2e-6)
                record={'dtype':str(dtype),'m':m,'h':h,**benchmark(fn,m,h,dtype),'status':'PASS'}
                records.append(record);print(record,flush=True)
        for h in (7,129):
            x,r,w,s=inputs(1,h,dtype);assert invoke(fn,x,r,w,s)==1
    (RESULTS/'tma-hardware-validation.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
