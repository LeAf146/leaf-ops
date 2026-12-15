#pragma once
#include "kernels.cuh"
namespace qkr {
inline cudaError_t check(int dtype,Args a,Params p){
  if(dtype<0||dtype>1||p.T<0||p.Hq<1||p.Hk<1||p.Hq%p.Hk||(p.D!=64&&p.D!=128&&p.D!=256)||p.R<0||p.R>p.D||p.R%2||p.eps<0||p.qoff<0||p.koff<0||p.voff<0||p.stride<std::max({p.qoff+p.Hq*p.D,p.koff+p.Hk*p.D,p.voff+p.Hk*p.D}))return cudaErrorInvalidValue;
  if(!p.T)return cudaSuccess;
  if(!a.input||!a.qw||!a.kw||(!a.cs&&p.R)||!a.qo||!a.ko||!a.vo)return cudaErrorInvalidValue;
  if(p.interleave<0||p.interleave>1||p.gemma<0||p.gemma>1||p.cache_type<0||p.cache_type>2||p.grid_order<0||p.grid_order>1||p.warps<1||p.warps>8)return cudaErrorInvalidValue;
  if(p.paged<0||p.paged>2||p.q_head_major<0||p.q_head_major>2)return cudaErrorInvalidValue;
  if(p.paged==2&&(p.cache_type!=0||p.q_head_major!=2))return cudaErrorInvalidValue;
  if(p.paged==1&&(!a.seq||!a.cache_pos||!a.block_table||p.block_size<1||p.max_blocks<1||p.num_pages<1))return cudaErrorInvalidValue;
  return cudaSuccess;
}
}
extern "C" int qkr_run(int dtype,qkr::Args a,qkr::Params p,void* stream){
  auto rc=qkr::check(dtype,a,p);if(rc!=cudaSuccess||!p.T)return int(rc);
  if(QKR_STAGE<2&&!a.scratch)return int(cudaErrorInvalidValue);
  return dtype==0?qkr::run<__half>(QKR_STAGE,a,p,(cudaStream_t)stream):qkr::run<__nv_bfloat16>(QKR_STAGE,a,p,(cudaStream_t)stream);
}
extern "C" int qkr_pdl(int dtype,qkr::Args a,qkr::Params p,void* copy,float* tail,void* stream){
  auto rc=qkr::check(dtype,a,p);if(rc!=cudaSuccess||!p.T)return int(rc);
  if(!copy||!tail)return int(cudaErrorInvalidValue);
#define CALL(T,D) qkr::pdl_launch<T,D>(a,p,copy,tail,(cudaStream_t)stream)
  if(dtype==0){if(p.D==64)return CALL(__half,64);if(p.D==128)return CALL(__half,128);return CALL(__half,256);}
  if(p.D==64)return CALL(__nv_bfloat16,64);if(p.D==128)return CALL(__nv_bfloat16,128);return CALL(__nv_bfloat16,256);
#undef CALL
}
