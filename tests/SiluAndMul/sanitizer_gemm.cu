// 为 SiLUAndMul 投影、MoE 与量化 GEMM 融合接口构造 Compute Sanitizer 检查用例。
#include "../../SiluAndMul/common/ops.cuh"
#include <dlfcn.h>
#include <vector>
#include <iostream>
using namespace sm;
#define CHECK(C) do{cudaError_t cuda_status_=(C);if(cuda_status_!=cudaSuccess){std::cerr<<cudaGetErrorString(cuda_status_)<<"\n";return 1;}}while(0)
using Fn=int(*)(const void*,const void*,void*,const int*,const int*,int,int,int,int,int,int,int,int,float,float,float,float,void*);
using QFn=int(*)(const void*,const void*,void*,float*,void*,void*,int,int,int,int,float,void*);
int main(int argc,char**argv){
    for(int i=1;i<argc;i++){
        std::string path=argv[i];void*lib=dlopen(argv[i],RTLD_NOW);if(!lib){std::cerr<<dlerror();return 2;}
        int m=3,k=33,d=129,e=path.find("step11")!=std::string::npos?3:1;
        __nv_bfloat16 *a,*w,*out,*q4,*s4;float*s8;int*expert;
        CHECK(cudaMalloc(&a,m*k*2));CHECK(cudaMalloc(&w,e*k*2*d*2));CHECK(cudaMalloc(&out,m*d*2));CHECK(cudaMalloc(&q4,m*((d+1)/2)));CHECK(cudaMalloc(&s4,m*((d+15)/16)));CHECK(cudaMalloc(&s8,m*((d+127)/128)*4));CHECK(cudaMalloc(&expert,m*4));
        CHECK(cudaMemset(a,0,m*k*2));CHECK(cudaMemset(w,0,e*k*2*d*2));std::vector<int> ids={0,e-1,0};CHECK(cudaMemcpy(expert,ids.data(),m*4,cudaMemcpyHostToDevice));
        int rc;
        if(path.find("step12")!=std::string::npos){auto fn=reinterpret_cast<QFn>(dlsym(lib,"launch_quant_gemm"));if(!fn)return 3;rc=fn(a,w,out,s8,q4,s4,m,k,d,0,1.f,nullptr);}
        else{auto fn=reinterpret_cast<Fn>(dlsym(lib,"launch_gemm"));if(!fn)return 4;rc=fn(a,w,out,expert,nullptr,m,k,d,e,0,0,1,1,1.702f,0.f,7.f,1.f,nullptr);}
        if(rc)return rc;CHECK(cudaDeviceSynchronize());
        CHECK(cudaFree(a));CHECK(cudaFree(w));CHECK(cudaFree(out));CHECK(cudaFree(q4));CHECK(cudaFree(s4));CHECK(cudaFree(s8));CHECK(cudaFree(expert));std::cout<<path<<" NATIVE_FUSION_PASS\n";dlclose(lib);
    }
}
