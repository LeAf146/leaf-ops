#pragma once
#include "ops.cuh"
namespace sm {
// A CTA owns paired gate/up projection columns, so its epilogue does not
// materialize the 2d projection. MODE 0=split weights, 1=interleaved, 2=MoE.
template<class T,int MODE> __global__ void projection(const T* a,const T* weights,T* out,const int* experts,int rows,int kdim,int d,int experts_count,Params p,const int* valid){
    __shared__ T at[16][32],gt[32][16],ut[32][16];
    int row=blockIdx.y*16+threadIdx.y,col=blockIdx.x*16+threadIdx.x;
    // MoE launches a dedicated expert dimension; rows are sorted into an
    // expert-indexed batch, padded rows skip stores but participate in barriers.
    int expert=MODE==2?blockIdx.z:0;
    bool active=row<rows&&(!valid||valid[row])&&(MODE!=2||experts[row]==expert);
    float gate=0,up=0;const T* w=weights+(int64_t)expert*kdim*2*d;
    for(int kb=0;kb<kdim;kb+=32){
        for(int q=threadIdx.x;q<32;q+=16)at[threadIdx.y][q]=active&&kb+q<kdim?a[(int64_t)row*kdim+kb+q]:T(0.f);
        for(int q=threadIdx.y;q<32;q+=16){
            if(col<d&&kb+q<kdim){int64_t index=(int64_t)(kb+q)*2*d;
                gt[q][threadIdx.x]=w[index+(MODE==1?2*col:col)];ut[q][threadIdx.x]=w[index+(MODE==1?2*col+1:d+col)];
            }else{gt[q][threadIdx.x]=T(0.f);ut[q][threadIdx.x]=T(0.f);}
        }
        __syncthreads();
#pragma unroll
        for(int q=0;q<32;q++){float v=f(at[threadIdx.y][q]);gate=fmaf(v,f(gt[q][threadIdx.x]),gate);up=fmaf(v,f(ut[q][threadIdx.x]),up);}
        __syncthreads();
    }
    if(active&&col<d)out[(int64_t)row*d+col]=activation<T>(f(t<T>(gate)),f(t<T>(up)),p);
}
}
#define GEMM_EXPORT(MODE) \
extern "C" int launch_gemm(const void* a,const void* weights,void* out,const int* experts,const int* valid,int rows,int k,int d,int e,int dtype,int act,int exp_mode,int narrow,float alpha,float beta,float limit,float linear_beta,void* stream){ \
    if(rows<0||k<=0||d<=0||e<=0||dtype<0||dtype>1)return int(cudaErrorInvalidValue);if(!rows)return 0; \
    if(!a||!weights||!out||((MODE)==2&&!experts))return int(cudaErrorInvalidValue); \
    sm::Params p=sm::params(0,act,exp_mode,narrow,alpha,beta,limit,linear_beta);dim3 block(16,16),grid((d+15)/16,(rows+15)/16,(MODE)==2?e:1);cudaStream_t st=static_cast<cudaStream_t>(stream); \
    if(dtype==0)sm::projection<__nv_bfloat16,MODE><<<grid,block,0,st>>>((const __nv_bfloat16*)a,(const __nv_bfloat16*)weights,(__nv_bfloat16*)out,experts,rows,k,d,e,p,valid); \
    else sm::projection<half,MODE><<<grid,block,0,st>>>((const half*)a,(const half*)weights,(half*)out,experts,rows,k,d,e,p,valid); \
    return int(cudaGetLastError()); \
}
