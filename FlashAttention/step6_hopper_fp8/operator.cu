#include "../common/attention.cuh"
#include <cuda_fp8.h>
// Orthogonal H is applied to BOTH Q and K. Applying it to Q alone changes QK^T.
// V is left unrotated, so no output inverse transform is necessary.
template<class T> __global__ void rotate_quant(const T* in,__nv_fp8_e4m3* out,float* scales,int rows,int d,int use_rotation){
    extern __shared__ float values[];__shared__ float red[256];int tid=threadIdx.x;
    if(tid<d)values[tid]=as_float(in[(int64_t)blockIdx.x*d+tid])*((tid&1)?-1.f:1.f);__syncthreads();
    if(use_rotation)for(int width=1;width<d;width*=2){float own=tid<d?values[tid]:0.f,other=tid<d?values[tid^width]:0.f;__syncthreads();if(tid<d)values[tid]=(tid&width)?other-own:own+other;__syncthreads();}
    float x=tid<d?values[tid]*(use_rotation?rsqrtf(float(d)):((tid&1)?-1.f:1.f)):0.f;
    red[tid]=fabsf(x);__syncthreads();for(int width=128;width;width>>=1){if(tid<width)red[tid]=fmaxf(red[tid],red[tid+width]);__syncthreads();}
    float scale=fmaxf(red[0]/448.f,1e-12f);if(!tid)scales[blockIdx.x]=scale;if(tid<d)out[(int64_t)blockIdx.x*d+tid]=__nv_fp8_e4m3(x/scale);
}
extern "C" int fp8_hadamard(int dtype,const void* input,void* output,float* scales,int rows,int d,int rotation,void* stream){
    if(dtype<1||dtype>2||rows<0||(d!=32&&d!=64&&d!=128&&d!=256))return int(cudaErrorInvalidValue);if(!rows)return 0;if(!input||!output||!scales)return int(cudaErrorInvalidValue);
    if(dtype==1)rotate_quant<__half><<<rows,256,d*4,(cudaStream_t)stream>>>((const __half*)input,(__nv_fp8_e4m3*)output,scales,rows,d,rotation);
    else rotate_quant<__nv_bfloat16><<<rows,256,d*4,(cudaStream_t)stream>>>((const __nv_bfloat16*)input,(__nv_fp8_e4m3*)output,scales,rows,d,rotation);
    return int(cudaGetLastError());
}
// Real layout conformance: FP8 V is transposed from [B,H,N,D] to [B,H,D,N]
// for the Hopper FP8 WGMMA operand layout expected by the specialized runner.
__global__ void transpose_v(const unsigned char* in,unsigned char* out,int n,int d,int bh){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<bh*n*d){int j=i%d,row=(i/d)%n,head=i/(n*d);out[(head*d+j)*n+row]=in[i];}}
extern "C" int fp8_v_layout(const void* input,void* output,int n,int d,int bh,void* stream){if(n<0||d<1||bh<1||!input||!output)return int(cudaErrorInvalidValue);transpose_v<<<(bh*n*d+255)/256,256,0,(cudaStream_t)stream>>>((const unsigned char*)input,(unsigned char*)output,n,d,bh);return int(cudaGetLastError());}
