# 在 SM100 上验证并计时 SiLUAndMul 的 256 位向量访存阶段，其他架构显式跳过。
import json
import torch
from validation import RESULTS,ROOT,load,run,inputs,reference,timing

def main():
    if torch.cuda.get_device_capability()[0]!=10:
        print('VECTOR256_NOT_EXECUTED: requires SM100; current=',torch.cuda.get_device_name());return
    torch.manual_seed(146);lib,fn=load('step04_vector256');results=[]
    for dtype in (torch.bfloat16,torch.float16):
        for m in (129,512,8192):
            for d in (3584,7168,8192):
                x,y,s=inputs(m,d,dtype);want=reference(x)
                rc=run(fn,x,y,s);assert rc==0,rc;torch.cuda.synchronize()
                torch.testing.assert_close(y,want,rtol=.01 if dtype==torch.bfloat16 else .002,atol=2e-5)
                results.append({'dtype':str(dtype),'m':m,'d':d,**timing(fn,m,d,dtype),'status':'PASS'})
    (RESULTS/'sm100-validation.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
