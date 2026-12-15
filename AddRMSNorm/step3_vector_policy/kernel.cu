#include "../common/api.cuh"
using namespace rms;
template<class T,int V> __global__ void vector_two_pass(T* x,T* r,const T* w,int h,int xs,int rs,float eps,int gemma) {
    __shared__ float tmp[32];float sum=0.f;
    T* xr=x+size_t(blockIdx.x)*xs;T* rr=r+size_t(blockIdx.x)*rs;
    for(int j=threadIdx.x;j<h/V;j+=blockDim.x) {
        auto a=reinterpret_cast<const Pack<T,V>*>(xr)[j];auto b=reinterpret_cast<const Pack<T,V>*>(rr)[j];
#pragma unroll
        for(int k=0;k<V;k++){b.v[k]=narrow<T>(fp32(a.v[k])+fp32(b.v[k]));sum=fmaf(fp32(b.v[k]),fp32(b.v[k]),sum);}
        reinterpret_cast<Pack<T,V>*>(rr)[j]=b;
    }
    float inv=rsqrtf(block_sum(sum,tmp)/h+eps);
    for(int j=threadIdx.x;j<h/V;j+=blockDim.x) {
        auto b=reinterpret_cast<const Pack<T,V>*>(rr)[j];auto g=reinterpret_cast<const Pack<T,V>*>(w)[j];
#pragma unroll
        for(int k=0;k<V;k++)b.v[k]=narrow<T>(fp32(b.v[k])*inv*(fp32(g.v[k])+gemma));
        reinterpret_cast<Pack<T,V>*>(xr)[j]=b;
    }
}
RMS_EXPORT(
    bool vec=h%8==0&&xs%8==0&&rs%8==0&&aligned(x,16)&&aligned(r,16)&&aligned(w,16)&&variant!=1;
    int nt=threads(h,vec?8:1,rows,policy);
    if(vec) vector_two_pass<T,8><<<rows,nt,0,st>>>((T*)x,(T*)r,(const T*)w,h,xs,rs,eps,gemma);
    else vector_two_pass<T,1><<<rows,nt,0,st>>>((T*)x,(T*)r,(const T*)w,h,xs,rs,eps,gemma);
)
