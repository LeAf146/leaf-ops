// 动态加载 attention 阶段，以多个 head 维度构造独立的 Compute Sanitizer 检查用例。
#include "../../FlashAttention/common/attention.cuh"
#include <dlfcn.h>
#include <iostream>
#define CHECK(C) do{cudaError_t e=(C);if(e!=cudaSuccess){std::cerr<<cudaGetErrorString(e)<<"\n";return 1;}}while(0)
using Fn=int(*)(int,const void*,const void*,const void*,float*,const int*,const int*,int,int,int,int,int,int,int,float*,float*,void*);
int main(int argc,char**argv){for(int x=1;x<argc;x++){void*lib=dlopen(argv[x],RTLD_NOW);if(!lib)return 2;auto fn=(Fn)dlsym(lib,"run_attention");if(!fn)return 3;for(int d:{32,64,128,256}){int B=1,H=4,Hk=2,M=17,N=31;size_t q=B*H*M*d*2,k=B*Hk*N*d*2;void*Q;void*K;void*V;float*O;int*ql;int*kl;float*S;float*P;CHECK(cudaMalloc(&Q,q));CHECK(cudaMalloc(&K,k));CHECK(cudaMalloc(&V,k));CHECK(cudaMalloc(&O,B*H*M*d*4));CHECK(cudaMalloc(&ql,4));CHECK(cudaMalloc(&kl,4));CHECK(cudaMalloc(&S,B*H*M*N*4));CHECK(cudaMalloc(&P,B*H*M*N*4));CHECK(cudaMemset(Q,0,q));CHECK(cudaMemset(K,0,k));CHECK(cudaMemset(V,0,k));int hq=M,hk=N;CHECK(cudaMemcpy(ql,&hq,4,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(kl,&hk,4,cudaMemcpyHostToDevice));int rc=fn(1,Q,K,V,O,ql,kl,B,H,Hk,M,N,d,1,S,P,nullptr);if(rc)return rc;CHECK(cudaDeviceSynchronize());std::cout<<argv[x]<<" D="<<d<<" PASS\n";cudaFree(Q);cudaFree(K);cudaFree(V);cudaFree(O);cudaFree(ql);cudaFree(kl);cudaFree(S);cudaFree(P);}dlclose(lib);}}
