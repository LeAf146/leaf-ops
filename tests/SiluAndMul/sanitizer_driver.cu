// 动态加载 SiLUAndMul 普通与 FP8 量化阶段，构造独立的 Compute Sanitizer 检查用例。
#include "../../SiluAndMul/common/ops.cuh"
#include <dlfcn.h>
#include <vector>
#include <iostream>
#include <cmath>
using namespace sm;
#define CHECK(C) do{cudaError_t e=(C);if(e!=cudaSuccess){std::cerr<<cudaGetErrorString(e)<<"\n";return 1;}}while(0)
using Fn=int(*)(const void*,void*,void*,int,int,int,int,int,int,int,int,int,float,float,float,float,int,const int*,void*);
using QFn=int(*)(const void*,void*,float*,int,int,int,int,int,int,int,int,int,int,int,float,float,float,float,const int*,void*);
int main(int argc,char**argv){
    for(int i=1;i<argc;i++){
        std::string path=argv[i];void*lib=dlopen(argv[i],RTLD_NOW);if(!lib){std::cerr<<dlerror();return 2;}
        int m=3,d=path.find("step02")!=std::string::npos?128:129;
        if(path.find("step08")!=std::string::npos)d=640;
        std::vector<__nv_bfloat16> x(m*2*d,__nv_bfloat16(.5f)),output(m*d);__nv_bfloat16 *a,*b,*scratch;
        CHECK(cudaMalloc(&a,x.size()*2));CHECK(cudaMalloc(&b,m*d*2));CHECK(cudaMalloc(&scratch,m*d*2));CHECK(cudaMemcpy(a,x.data(),x.size()*2,cudaMemcpyHostToDevice));
        if(path.find("step07")!=std::string::npos||path.find("step08")!=std::string::npos){
            auto fn=reinterpret_cast<QFn>(dlsym(lib,"launch_quant"));if(!fn)return 3;float*scales;CHECK(cudaMalloc(&scales,((d+63)/64)*4*4));
            for(int group:{64,128}){
                if(path.find("step08")!=std::string::npos&&d%group)continue;
                int rc=fn(a,b,scales,m,d,2*d,4,0,group,1,0,0,1,1,1.702f,0.f,7.f,1.f,nullptr,nullptr);if(rc)return rc;CHECK(cudaDeviceSynchronize());
            }
            CHECK(cudaFree(scales));
        }else{
            auto fn=reinterpret_cast<Fn>(dlsym(lib,"launch"));if(!fn)return 4;
            int rc=fn(a,b,scratch,m,d,2*d,d,0,0,0,1,1,1.702f,0.f,7.f,1.f,4,nullptr,nullptr);if(rc)return rc;CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(output.data(),b,m*d*2,cudaMemcpyDeviceToHost));
            float expected=float(__nv_bfloat16(float(__nv_bfloat16(.5f/(1+std::exp(-.5f))))*.5f));
            for(auto v:output)if(std::fabs(float(v)-expected)>.001f)return 5;
        }
        CHECK(cudaFree(a));CHECK(cudaFree(b));CHECK(cudaFree(scratch));std::cout<<path<<" NATIVE_PASS\n";dlclose(lib);
    }
}
