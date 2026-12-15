# 测量所选 FP8 GEMM 阶段在指定量化模式和形状下的耗时与有效吞吐。
import ctypes,json,argparse
import torch
from validation import ROOT,RESULTS,load,prepare,invoke,reference,timing,STAGES

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',default='all');args=parser.parse_args()
    torch.manual_seed(137);records=[]
    stages=STAGES if args.stage=='all' else [args.stage]
    for stage in stages:
        variant=STAGES.index(stage) if stage in STAGES else 3;lib,fn=load(stage);handle=ctypes.c_void_p();assert lib.create_blas(ctypes.byref(handle))==0
        modes=(0,1,2) if variant==0 else (0,) if variant==1 else (1,) if variant==2 else (2,)
        for dtype in (torch.bfloat16,torch.float16):
            for mode in modes:
                shapes=((1,128,1024),(8,576,1024)) if stage=='step17_decode_weight_reuse' else ((1,128,1024),(8,576,1024),(128,1024,1024),(4096,1024,1024)) if args.stage!='all' else ((8,576,1024),(128,1024,1024),(1024,1024,1024),(4096,1024,1024))
                for m,n,k in shapes:
                    x=prepare(m,n,k,mode,dtype,pow2=False)
                    def call():
                        rc=invoke(fn,x,handle)
                        if rc:raise RuntimeError(rc)
                    call();torch.cuda.synchronize();record={'stage':stage,'dtype':str(dtype),'mode':mode,'M':m,'N':n,'K':k,**timing(call)};record['useful_tflops']=2*m*n*k/(record['median_ms']*1e9);records.append(record)
            print(stage,dtype,'BENCHMARKED',flush=True)
        assert lib.destroy_blas(handle)==0
        path=RESULTS/'gemm-timings.json'
        existing=json.loads(path.read_text()) if path.exists() else []
        existing=[r for r in existing if r['stage']!=stage]+[r for r in records if r['stage']==stage]
        path.write_text(json.dumps(existing,indent=2)+'\n')
    print('GEMM_BENCHMARK_PASS',len(records))
if __name__=='__main__':main()
