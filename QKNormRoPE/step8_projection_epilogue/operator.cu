#include "../common/kernels.cuh"
using namespace qkr;
// One CTA owns a token and a full projected head: projection accumulators feed
// per-head RMS reduction and rotation without an intermediate QKV HBM tensor.
template<class T,bool INTERLEAVE> __global__ void projected(const T* input,const T* weights,Args a,Params p,int kdim,int width){
    __shared__ T norm[256];__shared__ float tmp[32];
    int t=blockIdx.x,h=blockIdx.y,j=threadIdx.x;bool isv=h>=p.Hq+p.Hk;
    int col=(h<p.Hq?p.qoff+h*p.D:h<p.Hq+p.Hk?p.koff+(h-p.Hq)*p.D:p.voff+(h-p.Hq-p.Hk)*p.D)+j;
    float sum=0.f;
    for(int k=0;k<kdim;k++)sum=fmaf(f(input[(int64_t)t*kdim+k]),f(weights[(int64_t)k*width+col]),sum);
    T v=cv<T>(sum);
    if(isv){int idx=p.paged==2?t*p.stride+p.voff+(h-p.Hq-p.Hk)*p.D+j:kvindex(p,a,t,h-p.Hq-p.Hk,j);if(p.cache_type==2)storekv<__nv_fp8_e4m3>(a.vo,idx,v);else if(p.cache_type==1)storekv<__half>(a.vo,idx,v);else storekv<T>(a.vo,idx,v);return;}
    float ss=block_sum(f(v)*f(v),tmp);norm[j]=cv<T>(f(v)*rsqrtf(ss/p.D+p.eps)*weight<T>(a,p,h,j));__syncthreads();
    p.interleave=INTERLEAVE;int partner=j<p.R?partner_index(p,j):j;
    emit<T>(a,p,t,h,j,rotate<T>(f(norm[j]),f(norm[partner]),a,p,t,j));
}
extern "C" int qkr_project(int dtype,const void* input,const void* weights,int kdim,int width,Args a,Params p,void* stream){
    if(dtype<0||dtype>1||p.T<0||kdim<1||width<std::max({p.qoff+p.Hq*p.D,p.koff+p.Hk*p.D,p.voff+p.Hk*p.D})||(p.D!=64&&p.D!=128&&p.D!=256)||p.R<0||p.R>p.D||p.R%2||p.Hq<1||p.Hk<1||p.Hq%p.Hk)return int(cudaErrorInvalidValue);
    if(!p.T)return 0;if(!input||!weights||!a.qo||!a.ko||!a.vo||!a.qw||!a.kw||(!a.cs&&p.R))return int(cudaErrorInvalidValue);
    cudaStream_t st=static_cast<cudaStream_t>(stream);dim3 grid(p.T,p.Hq+2*p.Hk);
#define RUN(T) if(p.interleave)projected<T,true><<<grid,p.D,0,st>>>((const T*)input,(const T*)weights,a,p,kdim,width);else projected<T,false><<<grid,p.D,0,st>>>((const T*)input,(const T*)weights,a,p,kdim,width)
    if(dtype==0){RUN(__half);}else{RUN(__nv_bfloat16);}
#undef RUN
    return int(cudaGetLastError());
}
