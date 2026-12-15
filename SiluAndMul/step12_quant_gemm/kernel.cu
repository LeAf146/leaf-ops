#include "../common/ops.cuh"
using namespace sm;
__device__ inline unsigned fp4_code(float x){
    float a=fabsf(x);const float levels[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    unsigned best=0;float distance=a;
#pragma unroll
    for(unsigned i=1;i<8;i++){float d=fabsf(a-levels[i]);if(d<distance||(d==distance&&!(i&1))){best=i;distance=d;}}
    return best|(signbit(x)?8u:0u);
}
template<class T> __global__ void quant_epilogue(const T* a,const T* w,__nv_fp8_e4m3* out8,float* scale8,unsigned char* out4,__nv_fp8_e4m3* scale4,int rows,int k,int d,float tensor_scale,Params p){
    __shared__ float values[128],warp_maxes[4],block_scales[8];
    int row=blockIdx.y,base=blockIdx.x*128,tid=threadIdx.x,col=base+tid;float gate=0,up=0;
    if(col<d)for(int kk=0;kk<k;kk++){float av=f(a[(int64_t)row*k+kk]);gate=fmaf(av,f(w[(int64_t)kk*2*d+col]),gate);up=fmaf(av,f(w[(int64_t)kk*2*d+d+col]),up);}
    float value=col<d?f(activation<T>(f(t<T>(gate)),f(t<T>(up)),p)):0.f;values[tid]=value;
    float maximum=fabsf(value);
    for(int off=8;off;off>>=1)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,off,16));
    if(tid%16==0){
        float s=fmaxf(fminf(maximum/(6.f*tensor_scale),448.f),1.f/512.f);
        __nv_fp8_e4m3 packed(s);block_scales[tid/16]=float(packed)*tensor_scale;
        int subgroup=(base+tid)/16;if(subgroup<(d+15)/16)scale4[(int64_t)row*((d+15)/16)+subgroup]=packed;
    }
    float max8=fabsf(value);
    for(int off=16;off;off>>=1)max8=fmaxf(max8,__shfl_xor_sync(0xffffffff,max8,off));
    if(tid%32==0)warp_maxes[tid/32]=max8;__syncthreads();
    if(!tid){float v=fmaxf(fmaxf(warp_maxes[0],warp_maxes[1]),fmaxf(warp_maxes[2],warp_maxes[3]));warp_maxes[0]=fmaxf(v/448.f,1e-12f);scale8[(int64_t)row*((d+127)/128)+blockIdx.x]=warp_maxes[0];}
    __syncthreads();
    if(col<d)out8[(int64_t)row*d+col]=__nv_fp8_e4m3(value/warp_maxes[0]);
    // One writer per byte; low nibble holds even column, high nibble the odd.
    if(tid<64){int local=tid*2,even=base+local;unsigned c0=fp4_code(values[local]/block_scales[local/16]);unsigned c1=fp4_code(values[local+1]/block_scales[(local+1)/16]);if(even<d)out4[(int64_t)row*((d+1)/2)+even/2]=c0|(c1<<4);}
}
extern "C" int launch_quant_gemm(const void* a,const void* weights,void* out8,float* scale8,void* out4,void* scale4,int rows,int k,int d,int dtype,float tensor_scale,void* stream){
    if(rows<0||k<1||d<1||dtype<0||dtype>1||tensor_scale<=0)return int(cudaErrorInvalidValue);
    if(!rows)return 0;if(!a||!weights||!out8||!scale8||!out4||!scale4)return int(cudaErrorInvalidValue);
    Params p=params(0,0,1,1,1.702f,0.f,7.f,1.f);dim3 grid((d+127)/128,rows);cudaStream_t st=static_cast<cudaStream_t>(stream);
    if(dtype==0)quant_epilogue<__nv_bfloat16><<<grid,128,0,st>>>((const __nv_bfloat16*)a,(const __nv_bfloat16*)weights,(__nv_fp8_e4m3*)out8,scale8,(unsigned char*)out4,(__nv_fp8_e4m3*)scale4,rows,k,d,tensor_scale,p);
    else quant_epilogue<half><<<grid,128,0,st>>>((const half*)a,(const half*)weights,(__nv_fp8_e4m3*)out8,scale8,(unsigned char*)out4,(__nv_fp8_e4m3*)scale4,rows,k,d,tensor_scale,p);
    return int(cudaGetLastError());
}
