#include "../common/api.cuh"
using namespace rms;
template<class T> __global__ void two_pass(T* x,T* r,const T* w,int h,int xs,int rs,float eps,int gemma) {
    __shared__ float tmp[32];float sum=0.f;
    T* xr=x+size_t(blockIdx.x)*xs;T* rr=r+size_t(blockIdx.x)*rs;
    for(int j=threadIdx.x;j<h;j+=blockDim.x) {T v=narrow<T>(fp32(xr[j])+fp32(rr[j]));rr[j]=v;sum=fmaf(fp32(v),fp32(v),sum);}
    float inv=rsqrtf(block_sum(sum,tmp)/h+eps);
    for(int j=threadIdx.x;j<h;j+=blockDim.x) xr[j]=narrow<T>(fp32(rr[j])*inv*(fp32(w[j])+gemma));
}
RMS_EXPORT(two_pass<T><<<rows,256,0,st>>>((T*)x,(T*)r,(const T*)w,h,xs,rs,eps,gemma);)
