#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>

namespace qkr {
// Input is [T, stride] with explicit Q/K/V offsets (and an optional gate gap).
struct Params {
  int T,Hq,Hk,D,R,stride,qoff,koff,voff;
  int interleave,gemma,cache_type,paged,q_head_major;
  int block_size,max_blocks,num_pages,grid_order,warps,cache_low_precision;
  float eps;
};
struct Args {
  const void* input; const void* qw; const void* kw; const void* cs;
  const int* pos; const int* seq; const int* cache_pos; const int* block_table;
  void* qo; void* ko; void* vo; void* scratch;
};
static_assert(sizeof(Params)==84,"ctypes layout");
template<class T> __device__ __forceinline__ float f(T x){return float(x);}
template<class T> __device__ __forceinline__ T cv(float x){return T(x);}
template<class T> struct alignas(8) Pack4 {T x[4];};
__device__ __forceinline__ float warp_sum(float x){for(int k=16;k;k>>=1)x+=__shfl_xor_sync(0xffffffff,x,k);return x;}
__device__ __forceinline__ float block_sum(float x,float* sm){
  int l=threadIdx.x&31,w=threadIdx.x>>5; x=warp_sum(x);if(!l)sm[w]=x;__syncthreads();
  x=threadIdx.x<(blockDim.x+31)/32?sm[l]:0; if(w==0)x=warp_sum(x);if(threadIdx.x==0)sm[0]=x;__syncthreads();return sm[0];
}
__device__ __forceinline__ float canonical_sumsq(float value,int d,float* squares,float* partial){
  int tid=threadIdx.x;squares[tid]=value;__syncthreads();
  float sum=0.f;
  if(tid<32*(d==256?2:1)){
    int first=(tid/32)*128+(tid%32)*4;
#pragma unroll
    for(int k=0;k<4;k++){float x=first+k<d?squares[first+k]:0.f;sum+=x*x;}
    sum=warp_sum(sum);if(tid%32==0)partial[tid/32]=sum;
  }
  __syncthreads();return partial[0]+(d==256?partial[1]:0.f);
}
__device__ __forceinline__ int qindex(Params p,int t,int h,int j){return p.q_head_major==2?t*p.stride+p.qoff+h*p.D+j:p.q_head_major?((h*p.T+t)*p.D+j):((t*p.Hq+h)*p.D+j);}
__device__ __forceinline__ int kvindex(Params p,Args a,int t,int h,int j){
  if(p.paged==2)return t*p.stride+p.koff+h*p.D+j;
  if(!p.paged)return (t*p.Hk+h)*p.D+j;
  int cp=a.cache_pos[t],s=a.seq[t]; if(cp<0||s<0||cp/p.block_size>=p.max_blocks)return -1;
  int page=a.block_table[s*p.max_blocks+cp/p.block_size];if(page<0||page>=p.num_pages)return -1;
  return ((page*p.block_size+cp%p.block_size)*p.Hk+h)*p.D+j;
}
template<class T> __device__ __forceinline__ float weight(Args a,Params p,int h,int j){return f((h<p.Hq?(const T*)a.qw:(const T*)a.kw)[j])+(p.gemma?1.f:0.f);}
template<class T> __device__ __forceinline__ float source(Args a,Params p,int t,int h,int j){return f(((const T*)a.input)[t*p.stride+(h<p.Hq?p.qoff+h*p.D:p.koff+(h-p.Hq)*p.D)+j]);}
template<class T> __device__ __forceinline__ float cacheval(Args a,Params p,int t,int pair,int half){
  int idx=(t*p.R/2+pair)*2+half;return p.cache_low_precision?f(((const T*)a.cs)[idx]):((const float*)a.cs)[idx];
}
template<class T> __device__ __forceinline__ T rotate(float own,float partner,Args a,Params p,int t,int j){
  if(j>=p.R)return cv<T>(own);
  int pair=p.interleave?j/2:j%(p.R/2);bool neg=p.interleave?((j&1)==0):(j<p.R/2);
  float c=cacheval<T>(a,p,t,pair,0),s=cacheval<T>(a,p,t,pair,1);
  float x=own*c,y=partner*s;
  if(p.cache_low_precision){x=f(cv<T>(x));y=f(cv<T>(y));}
  return cv<T>(neg?x-y:x+y);
}
__device__ __forceinline__ int partner_index(Params p,int j){return p.interleave?(j^1):(j<p.R/2?j+p.R/2:j-p.R/2);}
template<class C,class T> __device__ __forceinline__ void storekv(void* out,int idx,T x){if(idx>=0)((C*)out)[idx]=C(f(x));}
template<class T> __device__ __forceinline__ void emit(Args a,Params p,int t,int h,int j,T x){
  if(h<p.Hq)((T*)a.qo)[qindex(p,t,h,j)]=x;
  else {int idx=kvindex(p,a,t,h-p.Hq,j); if(p.cache_type==2)storekv<__nv_fp8_e4m3>(a.ko,idx,x);else if(p.cache_type==1)storekv<__half>(a.ko,idx,x);else storekv<T>(a.ko,idx,x);}
}
template<class T> __device__ __forceinline__ void emitv(Args a,Params p,int t,int h,int j){
  int idx=p.paged==2?t*p.stride+p.voff+h*p.D+j:kvindex(p,a,t,h,j);T x=((const T*)a.input)[t*p.stride+p.voff+h*p.D+j];
  if(p.paged==2&&a.vo==a.input)return;
  if(p.cache_type==2)storekv<__nv_fp8_e4m3>(a.vo,idx,x);else if(p.cache_type==1)storekv<__half>(a.vo,idx,x);else storekv<T>(a.vo,idx,x);
}

// Step 0: physically materialize Q/K/V, then launch two norms and two ropes.
template<class T> __global__ void split(Args a,Params p){int i=blockIdx.x*blockDim.x+threadIdx.x,n=p.T*(p.Hq+2*p.Hk)*p.D;if(i>=n)return;int j=i%p.D,h=(i/p.D)%(p.Hq+2*p.Hk),t=i/((p.Hq+2*p.Hk)*p.D);T* s=(T*)a.scratch;int off=h<p.Hq?p.qoff+h*p.D:(h<p.Hq+p.Hk?p.koff+(h-p.Hq)*p.D:p.voff+(h-p.Hq-p.Hk)*p.D);s[i]=((const T*)a.input)[t*p.stride+off+j];}
template<class T,bool K> __global__ void norm_sep(Args a,Params p){
  __shared__ float sm[32],values[256];int t=blockIdx.x,h=blockIdx.y,n=K?p.Hk:p.Hq;T* s=(T*)a.scratch;int span=(p.Hq+2*p.Hk)*p.D;T* row=s+t*span+(K?p.Hq*p.D:0)+h*p.D;float x=threadIdx.x<p.D?f(row[threadIdx.x]):0;float ss=canonical_sumsq(x,p.D,values,sm);float inv=rsqrtf(ss/p.D+p.eps);if(threadIdx.x<p.D)row[threadIdx.x]=cv<T>(x*inv*weight<T>(a,p,K?p.Hq+h:h,threadIdx.x));
}
template<class T,bool K> __global__ void rope_sep(Args a,Params p){int t=blockIdx.x,h=blockIdx.y,j=threadIdx.x;if(j>=p.D)return;T* s=(T*)a.scratch;T* row=s+t*(p.Hq+2*p.Hk)*p.D+(K?p.Hq*p.D:0)+h*p.D;float v=f(row[j]),o=j<p.R?f(row[partner_index(p,j)]):v;emit<T>(a,p,t,K?p.Hq+h:h,j,rotate<T>(v,o,a,p,t,j));if(K)emitv<T>(a,p,t,h,j);}

// Step 1: no split, one combined Q/K norm, one combined Q/K rotation.
template<class T> __global__ void norm_merged(Args a,Params p){__shared__ float sm[32],values[256];int t=blockIdx.x,h=blockIdx.y,j=threadIdx.x;float x=j<p.D?source<T>(a,p,t,h,j):0;float ss=canonical_sumsq(x,p.D,values,sm);if(j<p.D)((T*)a.scratch)[(t*(p.Hq+p.Hk)+h)*p.D+j]=cv<T>(x*rsqrtf(ss/p.D+p.eps)*weight<T>(a,p,h,j));}
template<class T> __global__ void rope_merged(Args a,Params p){int t=blockIdx.x,h=blockIdx.y,j=threadIdx.x;if(j>=p.D)return;T* row=(T*)a.scratch+(t*(p.Hq+p.Hk)+h)*p.D;float v=f(row[j]),o=j<p.R?f(row[partner_index(p,j)]):v;emit<T>(a,p,t,h,j,rotate<T>(v,o,a,p,t,j));if(h>=p.Hq)emitv<T>(a,p,t,h-p.Hq,j);}

// Step 2: block-per-head with shared normalized row and CTA reduction.
template<class T> __global__ void block_fused(Args a,Params p){__shared__ float sm[32],values[256];__shared__ T row[256];int t=blockIdx.x,h=blockIdx.y,j=threadIdx.x;float x=j<p.D?source<T>(a,p,t,h,j):0;float ss=canonical_sumsq(x,p.D,values,sm);if(j<p.D)row[j]=cv<T>(x*rsqrtf(ss/p.D+p.eps)*weight<T>(a,p,h,j));__syncthreads();if(j<p.D){float own=f(row[j]),other=j<p.R?f(row[partner_index(p,j)]):own;emit<T>(a,p,t,h,j,rotate<T>(own,other,a,p,t,j));if(h>=p.Hq)emitv<T>(a,p,t,h-p.Hq,j);}}

// Steps 3-7: 64-bit vectorized per-head loads; D=256 uses two warps/head.
template<class T,int D,bool PDL=false,bool INTERLEAVE=false> __global__ void warp_fused(Args a,Params p){
  p.interleave=INTERLEAVE;
#if __CUDA_ARCH__ >= 900
  if constexpr(PDL)cudaGridDependencySynchronize();
#endif
  constexpr int WPH=D==256?2:1;int warp=threadIdx.x/32,lane=threadIdx.x&31;
  int groups=(p.Hq+p.Hk+p.warps/WPH-1)/(p.warps/WPH),g,t;
  if(p.grid_order==0){g=blockIdx.x;t=blockIdx.y;}else{g=blockIdx.y;t=blockIdx.x;}
  int h=g*(p.warps/WPH)+warp/WPH,hw=warp%WPH;
  __shared__ float partial[8];__shared__ T normed[4][256];
  // D=256 blocks must have an even number of warps; every thread reaches barriers.
  bool active=h<p.Hq+p.Hk;int j0=hw*128+lane*4;T values[4];float sum=0;
  if(active&&j0<D){const T* src=(const T*)a.input+t*p.stride+(h<p.Hq?p.qoff+h*D:p.koff+(h-p.Hq)*D)+j0;
    if((reinterpret_cast<uintptr_t>(src)&7)==0){Pack4<T> v=*reinterpret_cast<const Pack4<T>*>(src);for(int k=0;k<4;k++)values[k]=v.x[k];}
    else for(int k=0;k<4;k++)values[k]=src[k];
    for(int k=0;k<4;k++){float x=f(values[k]);sum+=x*x;}
  }else for(int k=0;k<4;k++)values[k]=cv<T>(0);
  sum=warp_sum(sum);
  if constexpr(D==256){if(lane==0)partial[warp]=sum;__syncthreads();sum=partial[warp-hw]+partial[warp-hw+1];}
  float inv=rsqrtf(sum/D+p.eps);T normalized[4];
  for(int k=0;k<4;k++)normalized[k]=active&&j0+k<D?cv<T>(f(values[k])*inv*weight<T>(a,p,h,j0+k)):cv<T>(0);
  if constexpr(D==256){if(active)for(int k=0;k<4;k++)normed[warp/2][j0+k]=normalized[k];__syncthreads();}
  T output[4];for(int k=0;k<4;k++){
    int j=j0+k,partner=j<p.R?partner_index(p,j):j;float other;
    if constexpr(D==256)other=active?f(normed[warp/2][partner]):0;
    else {float z[4];for(int b=0;b<4;b++)z[b]=__shfl_sync(0xffffffff,f(normalized[b]),partner/4);other=z[partner%4];}
    output[k]=rotate<T>(f(normalized[k]),other,a,p,t,j);
  }
  if(active&&j0<D){
    // Contiguous output can retain 64-bit stores; page outputs use CacheT conversion.
    if(h<p.Hq){T* out=(T*)a.qo+qindex(p,t,h,j0);if((reinterpret_cast<uintptr_t>(out)&7)==0){Pack4<T> v;for(int k=0;k<4;k++)v.x[k]=output[k];*reinterpret_cast<Pack4<T>*>(out)=v;}else for(int k=0;k<4;k++)out[k]=output[k];}
    else for(int k=0;k<4;k++)emit<T>(a,p,t,h,j0+k,output[k]);
    if(h>=p.Hq)for(int k=0;k<4;k++)emitv<T>(a,p,t,h-p.Hq,j0+k);
  }
#if __CUDA_ARCH__ >= 900
  if constexpr(PDL)cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template<class T,bool PDL=false> void launch_warp(Args a,Params p,cudaStream_t s){
  int wph=p.D==256?2:1;p.warps=std::max(wph,std::min(8,p.warps));if(p.D==256)p.warps=(p.warps/2)*2;
  int groups=(p.Hq+p.Hk+p.warps/wph-1)/(p.warps/wph);dim3 grid=p.grid_order?dim3(p.T,groups):dim3(groups,p.T);
#define QKR_LAUNCH(DIM) if(p.interleave)warp_fused<T,DIM,PDL,true><<<grid,p.warps*32,0,s>>>(a,p);else warp_fused<T,DIM,PDL,false><<<grid,p.warps*32,0,s>>>(a,p)
  if(p.D==64){QKR_LAUNCH(64);}else if(p.D==128){QKR_LAUNCH(128);}else{QKR_LAUNCH(256);}
#undef QKR_LAUNCH
}

// Real dependent producer: publish the QKV copy, signal consumers, then finish
// independent tail work. The consumer synchronizes before reading the copy.
template<class T> __global__ void pdl_producer(const T* src,T* dst,int n,float* tail){
  int i=blockIdx.x*blockDim.x+threadIdx.x;for(int j=i;j<n;j+=gridDim.x*blockDim.x)dst[j]=src[j];
#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
  float v=float(i);for(int k=0;k<32;k++)v=fmaf(v,1.00001f,0.00001f);if(i<gridDim.x*blockDim.x)tail[i]=v;
}
template<class T,int D> cudaError_t pdl_launch(Args a,Params p,void* copy,float* tail,cudaStream_t s){
  int major=0;cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,0);if(major<9)return cudaErrorNotSupported;
  int blocks=std::min(128,(p.T*p.stride+255)/256);pdl_producer<T><<<blocks,256,0,s>>>((const T*)a.input,(T*)copy,p.T*p.stride,tail);
  a.input=copy;int wph=D==256?2:1;p.warps=std::max(wph,p.warps);if(D==256)p.warps=(p.warps/2)*2;
  int groups=(p.Hq+p.Hk+p.warps/wph-1)/(p.warps/wph);
  cudaLaunchConfig_t cfg{};cfg.gridDim=p.grid_order?dim3(p.T,groups):dim3(groups,p.T);cfg.blockDim=dim3(p.warps*32);cfg.stream=s;
  cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;attr.val.programmaticStreamSerializationAllowed=1;cfg.attrs=&attr;cfg.numAttrs=1;
  if(p.interleave)return cudaLaunchKernelEx(&cfg,warp_fused<T,D,true,true>,a,p);
  return cudaLaunchKernelEx(&cfg,warp_fused<T,D,true,false>,a,p);
}

template<class T> cudaError_t run(int stage,Args a,Params p,cudaStream_t s){
  if(!p.T)return cudaSuccess;if(p.D!=64&&p.D!=128&&p.D!=256)return cudaErrorInvalidValue;
  int threads=p.D;
  if(stage==0){split<T><<<(p.T*(p.Hq+2*p.Hk)*p.D+255)/256,256,0,s>>>(a,p);norm_sep<T,false><<<dim3(p.T,p.Hq),threads,0,s>>>(a,p);norm_sep<T,true><<<dim3(p.T,p.Hk),threads,0,s>>>(a,p);rope_sep<T,false><<<dim3(p.T,p.Hq),threads,0,s>>>(a,p);rope_sep<T,true><<<dim3(p.T,p.Hk),threads,0,s>>>(a,p);}
  else if(stage==1){norm_merged<T><<<dim3(p.T,p.Hq+p.Hk),threads,0,s>>>(a,p);rope_merged<T><<<dim3(p.T,p.Hq+p.Hk),threads,0,s>>>(a,p);}
  else if(stage==2)block_fused<T><<<dim3(p.T,p.Hq+p.Hk),threads,0,s>>>(a,p);
  else launch_warp<T>(a,p,s);
  return cudaGetLastError();
}
} // namespace qkr
