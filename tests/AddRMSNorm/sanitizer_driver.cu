// 动态加载 AddRMSNorm 普通阶段，检查不同精度、宽度、偏移及行步长，并供 Compute Sanitizer 运行。
#include "../../AddRMSNorm/common/api.cuh"
#include <dlfcn.h>
#include <vector>
#include <cmath>
#include <string>
#include <iostream>
using namespace rms;
#define CHECK(C) do{cudaError_t e=(C);if(e!=cudaSuccess){std::cerr<<cudaGetErrorString(e)<<"\n";return 1;}}while(0)
using Fn=int(*)(void*,void*,const void*,float*,int,int,int,int,int,float,int,int,int,int,void*);
template<class T> int run(Fn fn,int dtype,int m,int h,int offset){
    int xs=h+3,rs=h+5;size_t nx=size_t(m)*xs+offset,nr=size_t(m)*rs+offset;
    std::vector<T> xh(nx,T(42.f)),rh(nr,T(43.f)),wh(h);std::vector<float> want(size_t(m)*h);
    for(int j=0;j<h;j++)wh[j]=T(.75f+float(j%13)*.01f);
    for(int row=0;row<m;row++){
        double ss=0;for(int j=0;j<h;j++){xh[offset+row*xs+j]=T(float((j*11+row)%71-35)*.01f);rh[offset+row*rs+j]=T(float((j*7+row)%73-36)*.01f);float v=fp32(T(fp32(xh[offset+row*xs+j])+fp32(rh[offset+row*rs+j])));ss+=double(v)*v;want[size_t(row)*h+j]=v;}
        double inv=1/std::sqrt(ss/h+1e-6);for(int j=0;j<h;j++)want[size_t(row)*h+j]=float(want[size_t(row)*h+j]*inv*fp32(wh[j]));
    }
    T *x,*r,*w;float* scratch;
    CHECK(cudaMalloc(&x,nx*2));CHECK(cudaMalloc(&r,nr*2));CHECK(cudaMalloc(&w,h*2));CHECK(cudaMalloc(&scratch,m*4));
    CHECK(cudaMemcpy(x,xh.data(),nx*2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(r,rh.data(),nr*2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(w,wh.data(),h*2,cudaMemcpyHostToDevice));
    int rc=fn(x+offset,r+offset,w,scratch,m,h,xs,rs,xs,1e-6f,dtype,0,0,0,nullptr);
    if(rc){std::cerr<<"run rc="<<rc<<"\n";return 2;}
    CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(xh.data(),x,nx*2,cudaMemcpyDeviceToHost));
    for(int row=0;row<m;row++)for(int j=0;j<h;j++)if(std::fabs(fp32(xh[offset+row*xs+j])-want[size_t(row)*h+j])>.015f){std::cerr<<"reference mismatch\n";return 3;}
    CHECK(cudaFree(x));CHECK(cudaFree(r));CHECK(cudaFree(w));CHECK(cudaFree(scratch));return 0;
}
int main(int argc,char**argv){
    for(int i=1;i<argc;i++){void*lib=dlopen(argv[i],RTLD_NOW);if(!lib){std::cerr<<dlerror()<<"\n";return 4;}
        auto fn=reinterpret_cast<Fn>(dlsym(lib,"rms_run"));if(!fn)return 5;
        for(int h:{7,129,2048,4096,7168,16384})for(int offset:{0,1}){int rc=run<bf16>(fn,0,3,h,offset);if(rc)return rc;rc=run<__half>(fn,1,3,h,offset);if(rc)return rc;}
        std::cout<<argv[i]<<" NATIVE_CHECK_PASS\n";dlclose(lib);
    }
}
