# 比较 QKNormRoPE 阶段与基线的 ULP 误差，并验证多种模型的旋转缓存生成方案。
import ctypes,json,math
import torch
from validation import ROOT,RESULTS,load,case,check,invoke,reference,timing

def ordered(x):
    c=x.contiguous().view(torch.int16).int()&65535
    return torch.where(c>=32768,-(c-32768),c)

def main():
    torch.manual_seed(146);results=[]
    base,bfn=load('step0_split_five')
    for source in sorted(ROOT.glob('step[1-7]*/operator.so')):
        stage=source.parent.name;lib,fn=load(stage)
        for dtype in (torch.float16,torch.bfloat16):
            for d in (64,128,256):
                for interleave in (0,1):
                    a,p,t=case(m=31,d=d,dtype=dtype,interleave=interleave,r=d//2,low=True)
                    assert invoke(bfn,a,p,dtype)==0;torch.cuda.synchronize();refq=t['qo'].clone();refk=t['ko'].clone();refv=t['vo'].clone()
                    assert invoke(fn,a,p,dtype)==0;torch.cuda.synchronize()
                    maxulp=max(int((ordered(t['qo'])-ordered(refq)).abs().max()),int((ordered(t['ko'])-ordered(refk)).abs().max()))
                    assert maxulp<=2,(stage,str(dtype),d,maxulp)
                    results.append({'stage':stage,'dtype':str(dtype),'d':d,'interleave':interleave,'max_ulp_vs_step0':maxulp,'bit_diff_q':int((ordered(t['qo'])!=ordered(refq)).sum())})
    lib=ctypes.CDLL(str(ROOT/'step7_variants/operator.so'));fn=lib.qkr_build_cache
    fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*3+[ctypes.c_float]+[ctypes.c_int]*2+[ctypes.c_float]*4+[ctypes.c_int]+[ctypes.c_void_p];fn.restype=ctypes.c_int
    cache_records=[]
    for rd in (64,128):
        pairs=rd//2;sections=[pairs//3,pairs//3,pairs-2*(pairs//3)]
        positions=torch.tensor([[1,31,47],[23,51,7],[201,2,71]],device='cuda',dtype=torch.int32);section_gpu=torch.tensor(sections,device='cuda',dtype=torch.int32);factors=torch.linspace(1,4,pairs,device='cuda')
        for mode in (0,1,2):
            for scheme in (0,1,2):
                for cache_dtype in (0,1,2):
                    dtype=(torch.float32,torch.float16,torch.bfloat16)[cache_dtype];output=torch.empty((3,pairs,2),device='cuda',dtype=dtype)
                    rc=fn(positions.data_ptr(),factors.data_ptr(),section_gpu.data_ptr(),output.data_ptr(),3,rd,cache_dtype,10000.,mode,scheme,4.,1.1,32.,1.,4096,torch.cuda.current_stream().cuda_stream);assert rc==0,rc;torch.cuda.synchronize()
                    if mode==0:axes=[0]*pairs
                    elif mode==1:axes=[axis for axis,count in enumerate(sections) for _ in range(count)]
                    else:
                        axes=[];used=[0,0,0]
                        for _ in range(pairs):
                            for axis in range(3):
                                if used[axis]<sections[axis]:axes.append(axis);used[axis]+=1
                        axes=axes[:pairs]
                    idx=torch.arange(pairs,device='cuda',dtype=torch.float32);inv=10000.**(-idx/pairs)
                    if scheme==1:
                        low=rd*math.log(4096/(32*2*math.pi))/(2*math.log(10000));high=rd*math.log(4096/(1*2*math.pi))/(2*math.log(10000));ramp=((idx-math.floor(low))/max(math.ceil(high)-math.floor(low),1)).clamp(0,1);inv=inv*(1-ramp)+inv/4*ramp
                    elif scheme==2:inv=inv/factors
                    angle=positions[:,axes].float()*inv
                    expected=torch.stack((torch.cos(angle)*1.1,torch.sin(angle)*1.1),-1).to(dtype)
                    torch.testing.assert_close(output,expected,rtol=.009 if dtype==torch.bfloat16 else .002 if dtype==torch.float16 else 1e-4,atol=.001 if dtype!=torch.float32 else 1e-5)
                    cache_records.append({'r':rd,'mode':mode,'scheme':scheme,'dtype':str(dtype),'max_abs':float((output.float()-expected.float()).abs().max()),'status':'PASS'})
    (RESULTS/'baseline-bitexact.json').write_text(json.dumps(results,indent=2)+'\n');(RESULTS/'cache-model-validation.json').write_text(json.dumps(cache_records,indent=2)+'\n')
    print('BASELINE_ULP_PASS',len(results),'MODEL_CACHE_PASS',len(cache_records),flush=True)
if __name__=='__main__':main()
