// 为 QKNormRoPE 普通与分页 KV cache 路径构造独立的 Compute Sanitizer 检查用例。
#include "../../QKNormRoPE/common/kernels.cuh"
#include <dlfcn.h>
#include <iostream>
using namespace qkr;
#define CHECK(C) do{cudaError_t qkr_status_=(C);if(qkr_status_!=cudaSuccess){std::cerr<<cudaGetErrorString(qkr_status_)<<"\n";return 1;}}while(0)
using Fn=int(*)(int,Args,Params,void*);
int main(int argc,char**argv){
  for(int i=1;i<argc;i++){void*lib=dlopen(argv[i],RTLD_NOW);if(!lib)return 2;auto fn=(Fn)dlsym(lib,"qkr_run");if(!fn)return 3;
    for(int d:{64,128,256})for(int paged:{0,1}){Params p{};p.T=3;p.Hq=4;p.Hk=2;p.D=d;p.R=d;p.stride=(p.Hq+2*p.Hk)*d;p.qoff=0;p.koff=p.Hq*d;p.voff=(p.Hq+p.Hk)*d;p.eps=1e-6;p.paged=paged;p.block_size=4;p.max_blocks=2;p.num_pages=4;p.cache_type=0;p.cache_low_precision=1;p.warps=4;p.grid_order=0;
      size_t input=p.T*p.stride*2;__half *in,*qw,*kw,*qout,*kout,*vout,*cs;int *pos,*seq,*cp,*table;float* scratch;CHECK(cudaMalloc(&in,input));CHECK(cudaMalloc(&qw,d*2));CHECK(cudaMalloc(&kw,d*2));CHECK(cudaMalloc(&qout,p.T*p.Hq*d*2));CHECK(cudaMalloc(&kout,(paged?4*4*p.Hk*d:p.T*p.Hk*d)*2));CHECK(cudaMalloc(&vout,(paged?4*4*p.Hk*d:p.T*p.Hk*d)*2));CHECK(cudaMalloc(&cs,p.T*d*2));CHECK(cudaMalloc(&pos,p.T*4));CHECK(cudaMalloc(&seq,p.T*4));CHECK(cudaMalloc(&cp,p.T*4));CHECK(cudaMalloc(&table,2*2*4));CHECK(cudaMalloc(&scratch,input));CHECK(cudaMemset(in,0,input));CHECK(cudaMemset(qw,0,d*2));CHECK(cudaMemset(kw,0,d*2));CHECK(cudaMemset(cs,0,p.T*d*2));CHECK(cudaMemset(pos,0,p.T*4));CHECK(cudaMemset(seq,0,p.T*4));int hostcp[3]={0,1,2},hosttable[4]={0,1,2,3};CHECK(cudaMemcpy(cp,hostcp,3*4,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(table,hosttable,4*4,cudaMemcpyHostToDevice));Args a{in,qw,kw,cs,pos,seq,cp,table,qout,kout,vout,scratch};int rc=fn(0,a,p,nullptr);if(rc)return rc;CHECK(cudaDeviceSynchronize());std::cout<<argv[i]<<" d="<<d<<" paged="<<paged<<" PASS\n";
      CHECK(cudaFree(in));CHECK(cudaFree(qw));CHECK(cudaFree(kw));CHECK(cudaFree(qout));CHECK(cudaFree(kout));CHECK(cudaFree(vout));CHECK(cudaFree(cs));CHECK(cudaFree(pos));CHECK(cudaFree(seq));CHECK(cudaFree(cp));CHECK(cudaFree(table));CHECK(cudaFree(scratch));}
    dlclose(lib);
  }
}
