#include "../common/api.cuh"
using namespace rms;
template<class T> __global__ void add_sumsq(T* x,T* r,float* scratch,int h,int xs,int rs) {
    __shared__ float tmp[32];float sum=0.f;
    for(int j=threadIdx.x;j<h;j+=blockDim.x) {
        T v=narrow<T>(fp32(x[size_t(blockIdx.x)*xs+j])+fp32(r[size_t(blockIdx.x)*rs+j]));
        r[size_t(blockIdx.x)*rs+j]=v;sum=fmaf(fp32(v),fp32(v),sum);
    }
    sum=block_sum(sum,tmp);if(!threadIdx.x)scratch[blockIdx.x]=sum;
}
template<class T> __global__ void normalize(T* x,const T* r,const T* w,const float* scratch,int h,int xs,int rs,float eps,int gemma) {
    float inv=rsqrtf(scratch[blockIdx.x]/h+eps);
    for(int j=threadIdx.x;j<h;j+=blockDim.x) x[size_t(blockIdx.x)*xs+j]=narrow<T>(fp32(r[size_t(blockIdx.x)*rs+j])*inv*(fp32(w[j])+gemma));
}
RMS_EXPORT(
    if(!scratch) return int(cudaErrorInvalidValue);
    add_sumsq<T><<<rows,256,0,st>>>((T*)x,(T*)r,scratch,h,xs,rs);
    normalize<T><<<rows,256,0,st>>>((T*)x,(T*)r,(const T*)w,scratch,h,xs,rs,eps,gemma);
)
