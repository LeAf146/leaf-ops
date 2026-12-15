#include "../common/api.cuh"
using namespace rms;
// All four warps redundantly read/reduce a row. Each owns a disjoint quarter
// of output columns. In-place buffers require one CTA barrier before writes;
// truly barrier-free use is exposed through rms_redundant_outplace.
template<class T,int ITEMS,bool INPLACE> __global__ void redundant(const T* x,const T* r,T* y,T* updated,const T* w,int h,int xs,int rs,float eps,int gemma){
    int row=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;float v[ITEMS],ss=0;
#pragma unroll
    for(int k=0;k<ITEMS;k++){int j=lane+k*32;v[k]=j<h?fp32(narrow<T>(fp32(x[size_t(row)*xs+j])+fp32(r[size_t(row)*rs+j]))):0;ss=fmaf(v[k],v[k],ss);}
    float inv=rsqrtf(warp_sum(ss)/h+eps);
    if constexpr(INPLACE)__syncthreads();
#pragma unroll
    for(int k=0;k<ITEMS;k++)if(k%4==warp){int j=lane+k*32;if(j<h){updated[size_t(row)*rs+j]=narrow<T>(v[k]);y[size_t(row)*xs+j]=narrow<T>(v[k]*inv*(fp32(w[j])+gemma));}}
}
template<class T,bool INPLACE> void launch(const T* x,const T* r,T* y,T* updated,const T* w,int rows,int h,int xs,int rs,float eps,int gemma,cudaStream_t st){
#define RUN(N) redundant<T,N,INPLACE><<<rows,128,0,st>>>(x,r,y,updated,w,h,xs,rs,eps,gemma)
    if(h<=2048){RUN(64);}else if(h<=4096){RUN(128);}else if(h<=8192){RUN(256);}else{RUN(512);}
#undef RUN
}
RMS_EXPORT(
    if(h>16384)return int(cudaErrorNotSupported);
    launch<T,true>((T*)x,(T*)r,(T*)x,(T*)r,(const T*)w,rows,h,xs,rs,eps,gemma,st);
)
extern "C" int rms_redundant_outplace(const void* x,const void* r,void* y,void* updated,const void* w,int rows,int h,int xs,int rs,float eps,int dtype,int gemma,void* stream){
    int rc=validate(x,r,w,rows,h,xs,rs,xs);if(rc||!rows)return rc;
    if(!y||!updated||y==x||y==r||updated==x||updated==r||y==updated||h>16384||dtype<0||dtype>1)return int(cudaErrorInvalidValue);
    if(dtype==0)launch<bf16,false>((const bf16*)x,(const bf16*)r,(bf16*)y,(bf16*)updated,(const bf16*)w,rows,h,xs,rs,eps,gemma,static_cast<cudaStream_t>(stream));
    else launch<__half,false>((const __half*)x,(const __half*)r,(__half*)y,(__half*)updated,(const __half*)w,rows,h,xs,rs,eps,gemma,static_cast<cudaStream_t>(stream));
    return int(cudaGetLastError());
}
