// 为 QKNormRoPE 投影和 attention 融合接口构造独立的 Compute Sanitizer 检查用例。
#include "../../QKNormRoPE/common/kernels.cuh"
#include <dlfcn.h>
#include <iostream>
using namespace qkr;
#define CHECK(C) do{cudaError_t status_=(C);if(status_!=cudaSuccess){std::cerr<<cudaGetErrorString(status_)<<"\n";return 1;}}while(0)
using Projection=int(*)(int,const void*,const void*,int,int,Args,Params,void*);
using Attention=int(*)(int,Args,Params,void*,int,void*);
int main(int argc,char**argv){
  for(int file=1;file<argc;file++){void* lib=dlopen(argv[file],RTLD_NOW);if(!lib)return 2;
    for(int d:{64,128,256}){
      Params p{};p.T=3;p.Hq=4;p.Hk=2;p.D=d;p.R=d/2;p.stride=8*d;p.koff=4*d;p.voff=6*d;p.eps=1e-6;p.cache_low_precision=1;p.warps=4;
      __half *in,*qw,*kw,*cs,*qo,*ko,*vo,*a,*weights,*output;
      CHECK(cudaMalloc(&in,p.T*p.stride*2));CHECK(cudaMalloc(&qw,d*2));CHECK(cudaMalloc(&kw,d*2));CHECK(cudaMalloc(&cs,p.T*p.R*2));CHECK(cudaMalloc(&qo,p.T*p.Hq*d*2));CHECK(cudaMalloc(&ko,p.T*p.Hk*d*2));CHECK(cudaMalloc(&vo,p.T*p.Hk*d*2));CHECK(cudaMalloc(&a,p.T*33*2));CHECK(cudaMalloc(&weights,33*p.stride*2));CHECK(cudaMalloc(&output,p.T*p.Hq*d*2));
      CHECK(cudaMemset(in,0,p.T*p.stride*2));CHECK(cudaMemset(qw,0,d*2));CHECK(cudaMemset(kw,0,d*2));CHECK(cudaMemset(cs,0,p.T*p.R*2));CHECK(cudaMemset(a,0,p.T*33*2));CHECK(cudaMemset(weights,0,33*p.stride*2));
      Args args{};args.input=in;args.qw=qw;args.kw=kw;args.cs=cs;args.qo=qo;args.ko=ko;args.vo=vo;
      auto project=(Projection)dlsym(lib,"qkr_project");auto attn=(Attention)dlsym(lib,"qkr_attention");int rc=project?project(0,a,weights,33,p.stride,args,p,nullptr):attn?attn(0,args,p,output,1,nullptr):2;if(rc)return rc;CHECK(cudaDeviceSynchronize());
      CHECK(cudaFree(in));CHECK(cudaFree(qw));CHECK(cudaFree(kw));CHECK(cudaFree(cs));CHECK(cudaFree(qo));CHECK(cudaFree(ko));CHECK(cudaFree(vo));CHECK(cudaFree(a));CHECK(cudaFree(weights));CHECK(cudaFree(output));std::cout<<argv[file]<<" d="<<d<<" FUSION_PASS\n";
    }dlclose(lib);
  }
}
