#include "../common/api.cuh"
using namespace rms;
template<class T,int ITEMS> __global__ void warp_rows(T* x,T* r,const T* w,int rows,int h,int xs,int rs,float eps,int gemma) {
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(row>=rows)return;
    T* xr=x+size_t(row)*xs;T* rr=r+size_t(row)*rs;float v[ITEMS],sum=0.f;
#pragma unroll
    for(int k=0;k<ITEMS;k++){int j=lane+32*k;v[k]=0;if(j<h){T z=narrow<T>(fp32(xr[j])+fp32(rr[j]));v[k]=fp32(z);sum=fmaf(v[k],v[k],sum);rr[j]=z;}}
    float inv=rsqrtf(warp_sum(sum)/h+eps);
#pragma unroll
    for(int k=0;k<ITEMS;k++){int j=lane+32*k;if(j<h)xr[j]=narrow<T>(v[k]*inv*(fp32(w[j])+gemma));}
}
RMS_EXPORT(
    if(h<=2048)warp_rows<T,64><<<(rows+3)/4,128,0,st>>>((T*)x,(T*)r,(const T*)w,rows,h,xs,rs,eps,gemma);
    else if(h<=4096)warp_rows<T,128><<<(rows+3)/4,128,0,st>>>((T*)x,(T*)r,(const T*)w,rows,h,xs,rs,eps,gemma);
    else if(h<=8192)warp_rows<T,256><<<(rows+3)/4,128,0,st>>>((T*)x,(T*)r,(const T*)w,rows,h,xs,rs,eps,gemma);
    else if(h<=16384)warp_rows<T,512><<<(rows+3)/4,128,0,st>>>((T*)x,(T*)r,(const T*)w,rows,h,xs,rs,eps,gemma);
    else return int(cudaErrorNotSupported);
)
