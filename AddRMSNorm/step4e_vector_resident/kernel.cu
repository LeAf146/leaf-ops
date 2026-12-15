#include "../common/api.cuh"
using namespace rms;
template<class T,int V,int ITEMS> __global__ void vector_resident(T* x,T* r,const T* w,int h,int xs,int rs,float eps,int gemma){
    __shared__ float tmp[32];float v[ITEMS][V],sum=0;
    auto* xr=reinterpret_cast<Pack<T,V>*>(x+size_t(blockIdx.x)*xs);
    auto* rr=reinterpret_cast<Pack<T,V>*>(r+size_t(blockIdx.x)*rs);
    auto* gr=reinterpret_cast<const Pack<T,V>*>(w);
#pragma unroll
    for(int k=0;k<ITEMS;k++){int j=threadIdx.x+k*blockDim.x;
        if(j<h/V){auto a=xr[j],b=rr[j];
#pragma unroll
            for(int c=0;c<V;c++){b.v[c]=narrow<T>(fp32(a.v[c])+fp32(b.v[c]));v[k][c]=fp32(b.v[c]);sum=fmaf(v[k][c],v[k][c],sum);}rr[j]=b;}}
    float inv=rsqrtf(block_sum(sum,tmp)/h+eps);
#pragma unroll
    for(int k=0;k<ITEMS;k++){int j=threadIdx.x+k*blockDim.x;if(j<h/V){auto g=gr[j];Pack<T,V> y;
#pragma unroll
        for(int c=0;c<V;c++)y.v[c]=narrow<T>(v[k][c]*inv*(fp32(g.v[c])+gemma));xr[j]=y;}}
}
template<class T,int V> void launch_v(T* x,T* r,const T* w,int rows,int h,int xs,int rs,float eps,int gemma,int nt,cudaStream_t st){
    int n=(h+V*nt-1)/(V*nt);
#define RUN(I) vector_resident<T,V,I><<<rows,nt,0,st>>>(x,r,w,h,xs,rs,eps,gemma)
    if(n<=1){RUN(1);}else if(n<=2){RUN(2);}else if(n<=4){RUN(4);}else if(n<=8){RUN(8);}else if(n<=16){RUN(16);}else if(n<=32){RUN(32);}else{RUN(64);}
#undef RUN
}
RMS_EXPORT(
    if(h>16384)return int(cudaErrorNotSupported);
    bool vec=h%8==0&&xs%8==0&&rs%8==0&&aligned(x,16)&&aligned(r,16)&&aligned(w,16)&&variant!=1;
    int nt=std::min(256,threads(h,vec?8:1,rows,policy));
    if(vec)launch_v<T,8>((T*)x,(T*)r,(const T*)w,rows,h,xs,rs,eps,gemma,nt,st);
    else launch_v<T,1>((T*)x,(T*)r,(const T*)w,rows,h,xs,rs,eps,gemma,nt,st);
)
