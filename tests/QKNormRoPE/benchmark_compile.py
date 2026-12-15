# 比较 QKNormRoPE 的 torch.compile、eager 与原生实现的数值差异和耗时。
import importlib.util,json
import torch
from validation import ROOT,RESULTS,case,load,check,invoke
from validate_fusions import measure

def main():
    torch.manual_seed(146)
    spec=importlib.util.spec_from_file_location('qkrcompile',ROOT/'step10_compile_comparison/operator.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);compiled=mod.build();lib,fn=load('step3_warp_head');records=[]
    for dtype in (torch.float16,torch.bfloat16):
        for m in (1,8,128,512,4096):
            a,p,t=case(m=m,hq=32,hk=8,dtype=dtype)
            x=t['input'].reshape(m,p.stride)
            args=(x,t['qw'],t['kw'],t['cs'],p.Hq,p.Hk,p.D,p.R,False)
            ref=mod.pipeline(*args);got=compiled(*args)
            errors=[]
            for v,w in zip(got,ref):
                err=(v.float()-w.float()).abs();threshold=w.float().abs()*(.02 if dtype==torch.bfloat16 else .003)+.003
                nrmse=float(torch.linalg.vector_norm(v.float()-w.float())/torch.linalg.vector_norm(w.float()).clamp_min(1e-12))
                assert nrmse<.01,nrmse
                errors.append({'max_abs':float(err.max()),'strict_element_failures':int((err>threshold).sum()),'normalized_l2_error':nrmse})
            records.append({'dtype':str(dtype),'m':m,'errors':errors,'compiled':measure(lambda:compiled(*args)),'eager':measure(lambda:mod.pipeline(*args)),'native':measure(lambda:invoke(fn,a,p,dtype)),'status':'MEASURED_NUMERICAL_DIFFERENCES'})
            print('QKR_COMPILE_COMPARE',dtype,m,flush=True)
    (RESULTS/'compile-comparison.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
