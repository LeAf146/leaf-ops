# 在寄存器 P attention 源码基础上生成 cp.async 双缓冲阶段及其访存检查。
from pathlib import Path
root=Path(__file__).resolve().parent
source=(root/'step4c_register_p_mma/operator.cu').read_text()
source=source.replace('template<class T,int D> __global__ void register_p(Args a){','''template<class T,int D> __global__ void register_p(Args a){
    extern __shared__ __align__(16) unsigned char raw[];
    T* shared=reinterpret_cast<T*>(raw);''',1)
source=source.replace('    for(int start=0;start<a.N;start+=16){','''    if(a.N)stage_kv<T,16>(a,shared,b,h,0,true);
    for(int start=0;start<a.N;start+=16){
        int buffer=(start/16)&1;
        asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();
        if(start+16<a.N)stage_kv<T,16>(a,shared+(1-buffer)*32*D,b,h,start+16,true);
        T* staged_k=shared+buffer*32*D;
        T* staged_v=staged_k+16*D;''',1)
source=source.replace('kvget<T>(a,a.k,b,h,key,col)','staged_k[(key-start)*D+col]').replace('kvget<T>(a,a.k,b,h,key,col+1)','staged_k[(key-start)*D+col+1]').replace('kvget<T>(a,a.k,b,h,key,col+8)','staged_k[(key-start)*D+col+8]').replace('kvget<T>(a,a.k,b,h,key,col+9)','staged_k[(key-start)*D+col+9]')
source=source.replace('kvget<T>(a,a.v,b,h,key,d)','staged_v[(key-start)*D+d]').replace('kvget<T>(a,a.v,b,h,key+1,d)','staged_v[(key-start+1)*D+d]').replace('kvget<T>(a,a.v,b,h,key+8,d)','staged_v[(key-start+8)*D+d]').replace('kvget<T>(a,a.v,b,h,key+9,d)','staged_v[(key-start+9)*D+d]')
anchor='''            mma<T>(output[tile],pr,vr);
        }
    }'''
assert anchor in source;source=source.replace(anchor,'''            mma<T>(output[tile],pr,vr);
        }
        __syncthreads(); // all consumers finish before a stage is recycled
    }''',1)
source=source.replace('register_p<T,64><<<grid,128,0,st>>>','register_p<T,64><<<grid,128,4*16*64*sizeof(T),st>>>').replace('register_p<T,128><<<grid,128,0,st>>>','register_p<T,128><<<grid,128,4*16*128*sizeof(T),st>>>')
source=source.replace('    if(!a.q||!a.k||!a.v)return int(cudaErrorInvalidValue);','    if(!a.q||!a.k||!a.v||reinterpret_cast<uintptr_t>(a.k)%16||reinterpret_cast<uintptr_t>(a.v)%16)return int(cudaErrorInvalidValue);',1)
stage=root/'step4d_register_p_async';stage.mkdir(exist_ok=True);(stage/'operator.cu').write_text(source)
print('REGISTER_P_ASYNC_GENERATED')
