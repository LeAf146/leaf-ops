#include "../common/api.cuh"
#include <mma.h>
using namespace rms;
namespace wmma=nvcuda::wmma;
template<class T,bool TENSOR> __global__ void norm_gemm(const T* x,T* r,const T* gain,const T* weight,T* out,int rows,int h,int n,int xs,int rs,float eps,int gemma){
    extern __shared__ float cache[];
    __shared__ float tmp[32];
    __shared__ __align__(32) float atile[4][16*8],btile[4][8*16],ctile[4][16*16];
    int row=blockIdx.x;float ss=0;
    for(int k=threadIdx.x;k<h;k+=blockDim.x){T z=narrow<T>(fp32(x[size_t(row)*xs+k])+fp32(r[size_t(row)*rs+k]));r[size_t(row)*rs+k]=z;ss=fmaf(fp32(z),fp32(z),ss);cache[k]=fp32(z)*(fp32(gain[k])+gemma);}
    float inv=rsqrtf(block_sum(ss,tmp)/h+eps);
    if constexpr(!TENSOR){
        for(int col=threadIdx.x;col<n;col+=blockDim.x){float dot=0;for(int k=0;k<h;k++)dot=fmaf(cache[k],fp32(weight[size_t(k)*n+col]),dot);out[size_t(row)*n+col]=narrow<T>(dot*inv);}
    }else{
        int warp=threadIdx.x/32,lane=threadIdx.x%32;
        for(int base=warp*16;base<n;base+=64){
            wmma::fragment<wmma::accumulator,16,16,8,float> acc;wmma::fill_fragment(acc,0.f);
            for(int kb=0;kb<h;kb+=8){
                for(int i=lane;i<16*8;i+=32){int k=kb+i%8;atile[warp][i]=k<h?wmma::__float_to_tf32(cache[k]):0.f;}
                for(int i=lane;i<8*16;i+=32){int k=kb+i/16,col=base+i%16;btile[warp][i]=k<h&&col<n?wmma::__float_to_tf32(fp32(weight[size_t(k)*n+col])):0.f;}
                __syncwarp();
                wmma::fragment<wmma::matrix_a,16,16,8,wmma::precision::tf32,wmma::row_major> a;
                wmma::fragment<wmma::matrix_b,16,16,8,wmma::precision::tf32,wmma::row_major> b;
                wmma::load_matrix_sync(a,atile[warp],8);wmma::load_matrix_sync(b,btile[warp],16);wmma::mma_sync(acc,a,b,acc);
                __syncwarp();
            }
            wmma::store_matrix_sync(ctile[warp],acc,16,wmma::mem_row_major);__syncwarp();
            if(lane<16&&base+lane<n)out[size_t(row)*n+base+lane]=narrow<T>(ctile[warp][lane]*inv);
        }
    }
}
extern "C" int rms_gemm(const void* x,void* r,const void* gain,const void* weight,void* out,int rows,int h,int n,int xs,int rs,float eps,int dtype,int variant,int gemma,void* stream){
    int rc=validate(x,r,gain,rows,h,xs,rs,xs);if(rc||!rows)return rc;
    if(n<1||n>4096||h>16384||dtype<0||dtype>1||!weight||!out)return int(cudaErrorInvalidValue);
    cudaStream_t st=static_cast<cudaStream_t>(stream);
#define LAUNCH(T) if(variant==0){cudaError_t config=cudaFuncSetAttribute(norm_gemm<T,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,h*4);if(config!=cudaSuccess)return int(config);norm_gemm<T,false><<<rows,128,h*4,st>>>((const T*)x,(T*)r,(const T*)gain,(const T*)weight,(T*)out,rows,h,n,xs,rs,eps,gemma);}else{cudaError_t config=cudaFuncSetAttribute(norm_gemm<T,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,h*4);if(config!=cudaSuccess)return int(config);norm_gemm<T,true><<<rows,128,h*4,st>>>((const T*)x,(T*)r,(const T*)gain,(const T*)weight,(T*)out,rows,h,n,xs,rs,eps,gemma);}
    if(dtype==0){LAUNCH(bf16)}else{LAUNCH(__half)}
#undef LAUNCH
    return int(cudaGetLastError());
}
RMS_EXPORT(return int(cudaErrorNotSupported);)
