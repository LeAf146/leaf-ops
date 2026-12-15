#include "../common/ops.cuh"
using namespace sm;
__device__ inline void async16(void* dst,const void* src){
    unsigned address=unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(address),"l"(src):"memory");
}
template<class T,int GROUP> __global__ __launch_bounds__(128,2) void pipeline(const T* in,__nv_fp8_e4m3* out,float* scales,int d,int stride,int sld,int transpose,Params p,const int* valid){
    __shared__ __align__(16) T tiles[4][2][GROUP];__shared__ float reductions[4];
    int row=blockIdx.x,tid=threadIdx.x,lane=tid%32,warp=tid/32;
    if(valid&&!valid[row])return;
    int groups=d/GROUP;
    for(int i=0;i<4;i++){
        if(i<groups&&tid<GROUP/8){
            async16(tiles[i][0]+tid*8,in+(int64_t)row*stride+(p.layout==1?d:0)+i*GROUP+tid*8);
            async16(tiles[i][1]+tid*8,in+(int64_t)row*stride+(p.layout==1?0:d)+i*GROUP+tid*8);
        }
        asm volatile("cp.async.commit_group;":::"memory");
    }
    for(int i=0;i<groups;i++){
        int remaining=groups-i-1;
        if(remaining>=3)asm volatile("cp.async.wait_group 3;":::"memory");
        else if(remaining==2)asm volatile("cp.async.wait_group 2;":::"memory");
        else if(remaining==1)asm volatile("cp.async.wait_group 1;":::"memory");
        else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        T value=T(0.f);float amax=0;
        if(tid<GROUP){value=activation<T>(f(tiles[i%4][0][tid]),f(tiles[i%4][1][tid]),p);amax=fabsf(f(value));}
        for(int off=16;off;off>>=1)amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,off));
        if(!lane)reductions[warp]=amax;__syncthreads();
        float group_max=tid<4?reductions[tid]:0;
        if(!warp){for(int off=16;off;off>>=1)group_max=fmaxf(group_max,__shfl_xor_sync(0xffffffff,group_max,off));if(!tid)reductions[0]=fmaxf(group_max/448.f,1e-12f);}
        __syncthreads();float scale=reductions[0];
        if(tid<GROUP)out[(int64_t)row*d+i*GROUP+tid]=__nv_fp8_e4m3(f(value)/scale);
        if(!tid)scales[transpose?(int64_t)i*sld+row:(int64_t)row*sld+i]=scale;
        __syncthreads();
        if(i+4<groups&&tid<GROUP/8){
            async16(tiles[i%4][0]+tid*8,in+(int64_t)row*stride+(p.layout==1?d:0)+(i+4)*GROUP+tid*8);
            async16(tiles[i%4][1]+tid*8,in+(int64_t)row*stride+(p.layout==1?0:d)+(i+4)*GROUP+tid*8);
        }
        asm volatile("cp.async.commit_group;":::"memory");
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
}
extern "C" int launch_quant(const void* input,void* output,float* scales,int rows,int d,int istride,int sld,int dtype,int group,int transpose,int layout,int act,int exp_mode,int narrow,float alpha,float beta,float limit,float linear_beta,const int* valid,void* stream){
    if(rows<0||d<0||istride<2*d||dtype<0||dtype>1||(group!=64&&group!=128)||layout<0||layout>1||d%group||istride%8||!aligned(input,16))return int(cudaErrorInvalidValue);
    if(!rows||!d)return 0;if(!input||!output||!scales||sld<(transpose?rows:d/group)||(transpose&&sld%4))return int(cudaErrorInvalidValue);
    Params p=params(layout,act,exp_mode,narrow,alpha,beta,limit,linear_beta);cudaStream_t st=static_cast<cudaStream_t>(stream);
#define LAUNCH(T,G) pipeline<T,G><<<rows,128,0,st>>>((const T*)input,(__nv_fp8_e4m3*)output,scales,d,istride,sld,transpose,p,valid)
    if(dtype==0){if(group==64){LAUNCH(__nv_bfloat16,64);}else{LAUNCH(__nv_bfloat16,128);}}
    else{if(group==64){LAUNCH(half,64);}else{LAUNCH(half,128);}}
#undef LAUNCH
    return int(cudaGetLastError());
}
