#include "../common/api.cuh"
#include <cuda.h>
using namespace rms;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ inline unsigned smem_addr(const void* p){return unsigned(__cvta_generic_to_shared(p));}
__device__ inline void bar_init(uint64_t* b){asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(smem_addr(b)):"memory");}
__device__ inline void bar_arrive(uint64_t* b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(smem_addr(b)):"memory");}
__device__ inline void bar_expect(uint64_t* b,unsigned bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(smem_addr(b)),"r"(bytes):"memory");}
__device__ inline void bar_wait(uint64_t* b,unsigned phase){
    asm volatile("{.reg .pred done; wait_loop: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1; @!done bra wait_loop;}"::"r"(smem_addr(b)),"r"(phase):"memory");
}
__device__ inline void tma_row(void* dst,const CUtensorMap* map,int row,uint64_t* bar){
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {0, 0, %2}], [%3];"::"r"(smem_addr(dst)),"l"(map),"r"(row),"r"(smem_addr(bar)):"memory");
}
__device__ inline void tma_store(const CUtensorMap* map,int row,const void* src){
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {0, 0, %1}], [%2];"::"l"(map),"r"(row),"r"(smem_addr(src)):"memory");
}
__device__ inline void consumer_sync(){asm volatile("bar.sync 1, 256;":::"memory");}
#endif

template<class T> __global__ void tma_pipeline(const __grid_constant__ CUtensorMap xm,const __grid_constant__ CUtensorMap rm,T* x,T* r,const T* w,int rows,int h,int xs,int rs,float eps,int gemma){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) unsigned char memory[];
    T* data=reinterpret_cast<T*>(memory);
    __shared__ uint64_t full[2],empty[2];__shared__ float tmp[8];
    if(!threadIdx.x){for(int i=0;i<2;i++){bar_init(full+i);bar_init(empty+i);}}
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
    int count=(rows+gridDim.x-1-blockIdx.x)/gridDim.x;
    if(threadIdx.x<32){
        if(!threadIdx.x)for(int it=0;it<count;it++){
            int stage=it%2,row=blockIdx.x+it*gridDim.x;
            if(it>=2)bar_wait(empty+stage,((it/2)-1)&1);
            bar_expect(full+stage,4*h);
            tma_row(data+stage*2*h,&xm,row,full+stage);
            tma_row(data+stage*2*h+h,&rm,row,full+stage);
        }
    }else{
        int tid=threadIdx.x-32,lane=tid%32,warp=tid/32;
        for(int it=0;it<count;it++){
            int stage=it%2,row=blockIdx.x+it*gridDim.x;
            bar_wait(full+stage,(it/2)&1);
            T* sx=data+stage*2*h;T* sr=sx+h;float sum=0.f;
            for(int j=tid;j<h;j+=256){T v=narrow<T>(fp32(sx[j])+fp32(sr[j]));sr[j]=v;sum=fmaf(fp32(v),fp32(v),sum);}
            sum=warp_sum(sum);if(!lane)tmp[warp]=sum;consumer_sync();
            float acc=tid<8?tmp[tid]:0.f;if(!warp)acc=warp_sum(acc);
            if(!tid)tmp[0]=rsqrtf(acc/h+eps);consumer_sync();
            float inv=tmp[0];for(int j=tid;j<h;j+=256)sx[j]=narrow<T>(fp32(sr[j])*inv*(fp32(w[j])+gemma));
            asm volatile("fence.proxy.async.shared::cta;":::"memory");
            consumer_sync();
            if(!tid){
                tma_store(&xm,row,sx);tma_store(&rm,row,sr);
                asm volatile("cp.async.bulk.commit_group;":::"memory");
                asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");
                bar_arrive(empty+stage);
            }
            consumer_sync();
        }
    }
#endif
}
static CUresult encode(CUtensorMap* map,void* ptr,int rows,int h,int stride){
    uint64_t dims[3]={128,uint64_t(h/128),uint64_t(rows)};
    uint64_t strides[2]={256,uint64_t(stride)*2};
    uint32_t box[3]={128,uint32_t(h/128),1},element[3]={1,1,1};
    return cuTensorMapEncodeTiled(map,CU_TENSOR_MAP_DATA_TYPE_UINT16,3,ptr,dims,strides,box,element,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
RMS_EXPORT(
    cudaDeviceProp prop{};cudaGetDeviceProperties(&prop,0);if(prop.major<9)return int(cudaErrorNotSupported);
    if(h%128||h>16384||xs%8||rs%8||!aligned(x,16)||!aligned(r,16))return int(cudaErrorInvalidValue);
    CUtensorMap xm,rm;
    if(encode(&xm,x,rows,h,xs)!=CUDA_SUCCESS||encode(&rm,r,rows,h,rs)!=CUDA_SUCCESS)return int(cudaErrorInvalidValue);
    cudaError_t config=cudaFuncSetAttribute(tma_pipeline<T>,cudaFuncAttributeMaxDynamicSharedMemorySize,8*h);if(config!=cudaSuccess)return int(config);
    tma_pipeline<T><<<std::min(rows,prop.multiProcessorCount*2),288,8*h,st>>>(xm,rm,(T*)x,(T*)r,(const T*)w,rows,h,xs,rs,eps,gemma);
)
