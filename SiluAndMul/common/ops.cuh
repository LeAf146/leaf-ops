#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace sm {
template<class T> __device__ __forceinline__ float f(T x) { return float(x); }
template<class T> __device__ __forceinline__ T t(float x) { return T(x); }
template<int E> __device__ __forceinline__ float exponential(float x) {
  if constexpr(E==0) return expf(x);
  if constexpr(E==1) return __expf(x);
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x*1.4426950408889634f)); return y;
}
struct Params { int layout, act, exp_mode, narrow; float alpha, beta, limit, linear_beta; };
__device__ __forceinline__ float ex(float x,int mode) { if(mode==0) return exponential<0>(x); if(mode==1) return exponential<1>(x); return exponential<2>(x); }
__device__ __forceinline__ float gate_activation(float g,Params p) {
  if(p.act==1||p.act==2)g=fminf(g,p.limit);
  if(p.act==2)return g/(1.f+ex(-p.alpha*g,p.exp_mode));
  if(p.act==3)return p.beta*tanhf(g/p.beta)/(1.f+ex(-g,p.exp_mode));
  if(p.act==4)return 0.5f*g*(1.f+tanhf(0.7978845608028654f*(g+0.044715f*g*g*g)));
  return g/(1.f+ex(-g,p.exp_mode));
}
template<class T> __device__ __forceinline__ T activation(float g,float u,Params p) {
  float a=gate_activation(g,p);
  if(p.act==1||p.act==2)u=fminf(fmaxf(u,-p.limit),p.limit)+p.beta;
  else if(p.act==3)u=p.linear_beta*tanhf(u/p.linear_beta);
  if(p.narrow) a=f(t<T>(a));
  return t<T>(a*u);
}
template<class T> __device__ __forceinline__ void load_pair(const T* x,int row,int col,int d,int stride,int layout,float& g,float& u) {
  const T* b=x+(int64_t)row*stride;
  if(layout==2) {g=f(b[2*col]);u=f(b[2*col+1]);}
  else {g=f(b[(layout==1?d:0)+col]);u=f(b[(layout==1?0:d)+col]);}
}
template<class T,int V> struct alignas(V*2) Pack { T e[V]; };
template<class T> __device__ __forceinline__ float2 pair_float(const T* p);
template<> __device__ __forceinline__ float2 pair_float<half>(const half* p) {return __half22float2(*reinterpret_cast<const half2*>(p));}
template<> __device__ __forceinline__ float2 pair_float<__nv_bfloat16>(const __nv_bfloat16* p) {return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));}
inline bool aligned(const void* p,int n) { return reinterpret_cast<uintptr_t>(p)%n==0; }
inline Params params(int layout,int act,int exp,int narrow,float alpha,float beta,float limit,float linear_beta) {return {layout,act,exp,narrow,alpha,beta,limit,linear_beta};}
}

// Every ordinary stage exports the same ABI. strides count 16-bit elements.
#define SM_ARGS const void* input,void* output,void* scratch,int rows,int d,int istride,int ostride,int dtype,int layout,int act,int exp_mode,int narrow,float alpha,float beta,float limit,float linear_beta,int split,const int* valid,void* stream
#define SM_BODY using namespace sm; if(rows<0||d<0||istride<2*d||ostride<d||dtype<0||dtype>1||layout<0||layout>2||act<0||act>4||exp_mode<0||exp_mode>2||(narrow!=0&&narrow!=1)||limit<0||(act==3&&(beta<=0||linear_beta<=0))) return int(cudaErrorInvalidValue); if(rows==0||d==0) return 0; if(!input||!output||input==output)return int(cudaErrorInvalidValue); cudaStream_t st=static_cast<cudaStream_t>(stream); Params p=params(layout,act,exp_mode,narrow,alpha,beta,limit,linear_beta)
#define SM_EXPORT extern "C" int launch(SM_ARGS)
#define SM_DISPATCH(...) if(dtype==0) {using T=__nv_bfloat16; __VA_ARGS__;} else {using T=half; __VA_ARGS__;} return int(cudaGetLastError())
