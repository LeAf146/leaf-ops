#include "../common/api.cuh"
using namespace rms;
template<class T,int ITEMS> __global__ void resident(T* x,T* r,const T* w,int h,int xs,int rs,float eps,int gemma) {
    __shared__ float tmp[32];float sum=0.f,v[ITEMS];
    T* xr=x+size_t(blockIdx.x)*xs;T* rr=r+size_t(blockIdx.x)*rs;
#pragma unroll
    for(int k=0;k<ITEMS;k++) {int j=threadIdx.x+k*blockDim.x;v[k]=0.f;if(j<h){T z=narrow<T>(fp32(xr[j])+fp32(rr[j]));rr[j]=z;v[k]=fp32(z);sum=fmaf(v[k],v[k],sum);}}
    float inv=rsqrtf(block_sum(sum,tmp)/h+eps);
#pragma unroll
    for(int k=0;k<ITEMS;k++){int j=threadIdx.x+k*blockDim.x;if(j<h)xr[j]=narrow<T>(v[k]*inv*(fp32(w[j])+gemma));}
}
RMS_EXPORT(
    int nt=std::min(256,threads(h,1,rows,policy));int items=(h+nt-1)/nt;
    if(items<=4) resident<T,4><<<rows,nt,0,st>>>((T*)x,(T*)r,(const T*)w,h,xs,rs,eps,gemma);
    else if(items<=8) resident<T,8><<<rows,nt,0,st>>>((T*)x,(T*)r,(const T*)w,h,xs,rs,eps,gemma);
    else if(items<=16) resident<T,16><<<rows,nt,0,st>>>((T*)x,(T*)r,(const T*)w,h,xs,rs,eps,gemma);
    else if(items<=32) resident<T,32><<<rows,nt,0,st>>>((T*)x,(T*)r,(const T*)w,h,xs,rs,eps,gemma);
    else if(items<=64) resident<T,64><<<rows,nt,0,st>>>((T*)x,(T*)r,(const T*)w,h,xs,rs,eps,gemma);
    else return int(cudaErrorNotSupported);
)
