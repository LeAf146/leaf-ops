#include "../common/ops.cuh"
using namespace sm;
__device__ inline float warp_absmax(float v){for(int i=16;i;i>>=1)v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,i));return v;}
template<class T,int GROUP> __global__ void quant(const T* in,__nv_fp8_e4m3* out,float* scales,int rows,int d,int stride,int sld,bool transpose,Params p,const int* valid){
    int groups=(d+GROUP-1)/GROUP,group=blockIdx.x%groups,row=blockIdx.x/groups;
    if(row>=rows||(valid&&!valid[row]))return;int lane=threadIdx.x;T values[GROUP/32];float amax=0;
#pragma unroll
    for(int k=0;k<GROUP/32;k++){int j=group*GROUP+lane+k*32;values[k]=T(0.f);if(j<d){float g,u;load_pair(in,row,j,d,stride,p.layout,g,u);values[k]=activation<T>(g,u,p);amax=fmaxf(amax,fabsf(f(values[k])));}}
    float scale=fmaxf(warp_absmax(amax)/448.f,1e-12f);
    if(!lane)scales[transpose?(int64_t)group*sld+row:(int64_t)row*sld+group]=scale;
#pragma unroll
    for(int k=0;k<GROUP/32;k++){int j=group*GROUP+lane+k*32;if(j<d)out[(int64_t)row*d+j]=__nv_fp8_e4m3(f(values[k])/scale);}
}
extern "C" int launch_quant(const void* input,void* output,float* scales,int rows,int d,int istride,int sld,int dtype,int group,int transpose,int layout,int act,int exp_mode,int narrow,float alpha,float beta,float limit,float linear_beta,const int* valid,void* stream){
    if(rows<0||d<0||istride<2*d||dtype<0||dtype>1||(group!=64&&group!=128)||layout<0||layout>2)return int(cudaErrorInvalidValue);
    if(!rows||!d)return 0;
    if(!input||!output||!scales||sld<(transpose?rows:(d+group-1)/group)||(transpose&&sld%4))return int(cudaErrorInvalidValue);
    Params p=params(layout,act,exp_mode,narrow,alpha,beta,limit,linear_beta);cudaStream_t st=static_cast<cudaStream_t>(stream);
#define LAUNCH(T,G) quant<T,G><<<rows*((d+G-1)/G),32,0,st>>>((const T*)input,(__nv_fp8_e4m3*)output,scales,rows,d,istride,sld,transpose,p,valid)
    if(dtype==0){if(group==64){LAUNCH(__nv_bfloat16,64);}else{LAUNCH(__nv_bfloat16,128);}}
    else{if(group==64){LAUNCH(half,64);}else{LAUNCH(half,128);}}
#undef LAUNCH
    return int(cudaGetLastError());
}
