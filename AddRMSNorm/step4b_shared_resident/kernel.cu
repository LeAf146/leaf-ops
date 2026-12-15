#include "../common/api.cuh"
using namespace rms;
template<class T> __global__ void shared_resident(T* x,T* r,const T* w,int h,int xs,int rs,float eps,int gemma) {
    extern __shared__ unsigned char bytes[];T* cache=reinterpret_cast<T*>(bytes);
    __shared__ float tmp[32];float sum=0.f;
    T* xr=x+size_t(blockIdx.x)*xs;T* rr=r+size_t(blockIdx.x)*rs;
    for(int j=threadIdx.x;j<h;j+=blockDim.x){T v=narrow<T>(fp32(xr[j])+fp32(rr[j]));rr[j]=v;cache[j]=v;sum=fmaf(fp32(v),fp32(v),sum);}
    float inv=rsqrtf(block_sum(sum,tmp)/h+eps);
    for(int j=threadIdx.x;j<h;j+=blockDim.x)xr[j]=narrow<T>(fp32(cache[j])*inv*(fp32(w[j])+gemma));
}
RMS_EXPORT(
    if(h>24000) return int(cudaErrorNotSupported);
    shared_resident<T><<<rows,threads(h,1,rows,policy),size_t(h)*sizeof(T),st>>>((T*)x,(T*)r,(const T*)w,h,xs,rs,eps,gemma);
)
