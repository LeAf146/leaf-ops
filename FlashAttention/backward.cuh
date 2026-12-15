#pragma once
#include "attention.cuh"
__device__ float backward_sum(float value,float* shared){for(int d=16;d;d>>=1)value+=__shfl_xor_sync(0xffffffff,value,d);if(threadIdx.x%32==0)shared[threadIdx.x/32]=value;__syncthreads();if(!threadIdx.x){float sum=0;for(int d=0;d<blockDim.x/32;d++)sum+=shared[d];shared[0]=sum;}__syncthreads();return shared[0];}
template<class T> __global__ void coefficients(Args a,const float* prob,const float* gradout,float* ds){
    int row=blockIdx.x,key=blockIdx.y,i=row%a.M,h=(row/a.M)%a.H,b=row/(a.M*a.H);__shared__ float sums[8];float dot=0;
    for(int d=threadIdx.x;d<a.D;d+=blockDim.x)dot=fmaf(gradout[qbase(a,b,h,i)+d],as_float(((const T*)a.v)[kvbase(a,b,h,key)+d])-a.out[qbase(a,b,h,i)+d],dot);
    dot=backward_sum(dot,sums);if(!threadIdx.x)ds[int64_t(row)*a.N+key]=prob[int64_t(row)*a.N+key]*dot*a.scale;
}
template<class T,int KEYS> __global__ void atomic_backward(Args a,const float* prob,const float* gradout,const float* ds,float* dq,float* dk,float* dv){
    int row=blockIdx.x,first=blockIdx.y*KEYS,i=row%a.M,h=(row/a.M)%a.H,b=row/(a.M*a.H),d=threadIdx.x;if(d>=a.D)return;float querygrad=0;
#pragma unroll
    for(int offset=0;offset<KEYS;offset++){int key=first+offset;if(key<a.N){float s=ds[int64_t(row)*a.N+key];querygrad=fmaf(s,as_float(((const T*)a.k)[kvbase(a,b,h,key)+d]),querygrad);atomicAdd(dk+kvbase(a,b,h,key)+d,s*as_float(((const T*)a.q)[qbase(a,b,h,i)+d]));atomicAdd(dv+kvbase(a,b,h,key)+d,prob[int64_t(row)*a.N+key]*gradout[qbase(a,b,h,i)+d]);}}
    atomicAdd(dq+qbase(a,b,h,i)+d,querygrad);
}
template<class T> __global__ void fixed_dq(Args a,const float* ds,float* dq){
    int row=blockIdx.x,d=threadIdx.x,i=row%a.M,h=(row/a.M)%a.H,b=row/(a.M*a.H);if(d>=a.D)return;float sum=0;for(int key=0;key<a.N;key++)sum=fmaf(ds[int64_t(row)*a.N+key],as_float(((const T*)a.k)[kvbase(a,b,h,key)+d]),sum);dq[qbase(a,b,h,i)+d]=sum;
}
template<class T> __global__ void fixed_dkdv(Args a,const float* prob,const float* gradout,const float* ds,float* dk,float* dv){
    int key=blockIdx.x,hk=blockIdx.y,b=blockIdx.z,d=threadIdx.x;if(d>=a.D)return;float sumk=0,sumv=0;
    for(int grouped=0;grouped<a.H/a.Hk;grouped++){int h=hk*(a.H/a.Hk)+grouped;for(int i=0;i<a.M;i++){int row=(b*a.H+h)*a.M+i;sumk=fmaf(ds[int64_t(row)*a.N+key],as_float(((const T*)a.q)[qbase(a,b,h,i)+d]),sumk);sumv=fmaf(prob[int64_t(row)*a.N+key],gradout[qbase(a,b,h,i)+d],sumv);}}
    int64_t idx=((int64_t)b*a.Hk+hk)*a.N*a.D+key*a.D+d;dk[idx]=sumk;dv[idx]=sumv;
}
extern "C" int attention_backward(int dtype,Args a,const float* probabilities,const float* gradout,float* ds,float* dq,float* dk,float* dv,void* stream){
    if(dtype<1||dtype>2||a.B<0||a.M<0||a.N<0||a.H<1||a.Hk<1||a.H%a.Hk||a.D<1||a.D>256)return int(cudaErrorInvalidValue);
    if(!a.B||!a.M)return 0;if(!probabilities||!gradout||!ds||!dq||!dk||!dv)return int(cudaErrorInvalidValue);cudaStream_t st=(cudaStream_t)stream;int rows=a.B*a.H*a.M;
    cudaMemsetAsync(dq,0,int64_t(rows)*a.D*4,st);cudaMemsetAsync(dk,0,int64_t(a.B)*a.Hk*a.N*a.D*4,st);cudaMemsetAsync(dv,0,int64_t(a.B)*a.Hk*a.N*a.D*4,st);
#define RUN(T) coefficients<T><<<dim3(rows,a.N),256,0,st>>>(a,probabilities,gradout,ds);if constexpr(BACKWARD_MODE==2){fixed_dq<T><<<rows,256,0,st>>>(a,ds,dq);fixed_dkdv<T><<<dim3(a.N,a.Hk,a.B),256,0,st>>>(a,probabilities,gradout,ds,dk,dv);}else if constexpr(BACKWARD_MODE==1){atomic_backward<T,2><<<dim3(rows,(a.N+1)/2),256,0,st>>>(a,probabilities,gradout,ds,dq,dk,dv);}else{atomic_backward<T,1><<<dim3(rows,a.N),256,0,st>>>(a,probabilities,gradout,ds,dq,dk,dv);}
    if(dtype==1){RUN(__half);}else{RUN(__nv_bfloat16);}
#undef RUN
    return int(cudaGetLastError());
}
