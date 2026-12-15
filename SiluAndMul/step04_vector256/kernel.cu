#include "../common/ops.cuh"
using namespace sm;
struct alignas(32) Words256 { unsigned v[8]; };
__device__ inline Words256 load256(const void* p){Words256 x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];":"=r"(x.v[0]),"=r"(x.v[1]),"=r"(x.v[2]),"=r"(x.v[3]),"=r"(x.v[4]),"=r"(x.v[5]),"=r"(x.v[6]),"=r"(x.v[7]):"l"(p):"memory");
#endif
    return x;
}
__device__ inline void store256(void* p,Words256 x){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"::"l"(p),"r"(x.v[0]),"r"(x.v[1]),"r"(x.v[2]),"r"(x.v[3]),"r"(x.v[4]),"r"(x.v[5]),"r"(x.v[6]),"r"(x.v[7]):"memory");
#endif
}
template<class T> __global__ void wide(const T* in,T* out,int d,int stride,int ostride,Params p,const int* valid){
    int row=blockIdx.x;if(valid&&!valid[row])return;
    for(int col=threadIdx.x;col<d/16;col+=blockDim.x){
        Words256 g=load256(in+(int64_t)row*stride+(p.layout==1?d:0)+col*16),u=load256(in+(int64_t)row*stride+(p.layout==1?0:d)+col*16),y;
        auto* gp=reinterpret_cast<T*>(&g);auto* up=reinterpret_cast<T*>(&u);auto* yp=reinterpret_cast<T*>(&y);
#pragma unroll
        for(int i=0;i<16;i++)yp[i]=activation<T>(f(gp[i]),f(up[i]),p);
        store256(out+(int64_t)row*ostride+col*16,y);
    }
}
SM_EXPORT{SM_BODY;
    cudaDeviceProp prop{};cudaGetDeviceProperties(&prop,0);if(prop.major!=10)return int(cudaErrorNotSupported);
    if(rows<=128||d%16||istride%16||ostride%16||!aligned(input,32)||!aligned(output,32)||layout==2)return int(cudaErrorInvalidValue);
    SM_DISPATCH(wide<T><<<rows,256,0,st>>>((const T*)input,(T*)output,d,istride,ostride,p,valid););
}
