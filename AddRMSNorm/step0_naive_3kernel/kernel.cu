#include "../common/api.cuh"
using namespace rms;
template<class T> __global__ void add(T* x,T* r,int rows,int h,int xs,int rs) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<size_t(rows)*h) {int row=i/h,j=i%h; r[size_t(row)*rs+j]=narrow<T>(fp32(x[size_t(row)*xs+j])+fp32(r[size_t(row)*rs+j]));}
}
template<class T> __global__ void sumsq(const T* r,float* scratch,int h,int rs) {
    __shared__ float tmp[32]; float sum=0.f;
    for(int j=threadIdx.x;j<h;j+=blockDim.x) {float v=fp32(r[size_t(blockIdx.x)*rs+j]);sum=fmaf(v,v,sum);}
    sum=block_sum(sum,tmp);if(!threadIdx.x)scratch[blockIdx.x]=sum;
}
template<class T> __global__ void normalize(T* x,const T* r,const T* w,const float* scratch,int h,int xs,int rs,float eps,int gemma) {
    float inv=rsqrtf(scratch[blockIdx.x]/h+eps);
    for(int j=threadIdx.x;j<h;j+=blockDim.x) x[size_t(blockIdx.x)*xs+j]=narrow<T>(fp32(r[size_t(blockIdx.x)*rs+j])*inv*(fp32(w[j])+gemma));
}
RMS_EXPORT(
    if(!scratch) return int(cudaErrorInvalidValue);
    add<T><<<unsigned((size_t(rows)*h+255)/256),256,0,st>>>((T*)x,(T*)r,rows,h,xs,rs);
    sumsq<T><<<rows,256,0,st>>>((T*)r,scratch,h,rs);
    normalize<T><<<rows,256,0,st>>>((T*)x,(T*)r,(const T*)w,scratch,h,xs,rs,eps,gemma);
)
