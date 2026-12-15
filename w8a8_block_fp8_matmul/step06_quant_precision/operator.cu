#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ float asfloat(__half x){return __half2float(x);}__device__ float asfloat(__nv_bfloat16 x){return __bfloat162float(x);}
__device__ unsigned rng(unsigned x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
__device__ __nv_fp8_e4m3 quant8(float x,int stochastic,unsigned seed){
    if(!stochastic)return __nv_fp8_e4m3(x);float mag=fminf(fabsf(x),448.f);__nv_fp8_e4m3 near(mag);unsigned code=near.__x;float val=float(near);unsigned low=val>mag&&code?code-1:code,high=val<mag?min(code+1,126u):code;
    __nv_fp8_e4m3 l,h;l.__x=low;h.__x=high;float lo=float(l),hi=float(h),u=float(rng(seed)>>8)*0x1p-24f;near.__x=(hi>lo&&u<(mag-lo)/(hi-lo)?high:low)|(signbit(x)?128:0);return near;
}
template<class T> __global__ void quantize(const T* in,__nv_fp8_e4m3* out,float* scales,unsigned char* e8,int rows,int k,int kp,int ld,int mode,int is_b,int pow2,int stochastic,unsigned seed){
    int tile=blockIdx.x,group=mode==2?tile/(is_b?(rows+127)/128:rows):0,index=mode==2?tile%(is_b?(rows+127)/128:rows):mode==1?tile:0;
    int row0=mode==0?0:mode==1?index:is_b?index*128:index;
    int rowcount=mode==0?rows:mode==2&&is_b?min(128,rows-row0):1;
    int col0=mode==2?group*128:0,width=mode==2?128:kp;
    __shared__ float red[256];float mx=0;
    for(int i=threadIdx.x;i<rowcount*width;i+=256){int row=row0+i/width,col=col0+i%width;float x=col<k?asfloat(in[(int64_t)row*k+col]):0.f;mx=fmaxf(mx,fabsf(x));}
    red[threadIdx.x]=mx;__syncthreads();for(int d=128;d;d>>=1){if(threadIdx.x<d)red[threadIdx.x]=fmaxf(red[threadIdx.x],red[threadIdx.x+d]);__syncthreads();}
    float scale=fmaxf(red[0]/448.f,1e-12f);if(pow2)scale=exp2f(ceilf(log2f(scale)));int scale_index=mode==0?0:mode==1?index:group*ld+index;
    if(!threadIdx.x){scales[scale_index]=scale;if(e8)e8[scale_index]=(unsigned char)(max(1,min(254,int(log2f(scale))+127)));}
    for(int i=threadIdx.x;i<rowcount*width;i+=256){int row=row0+i/width,col=col0+i%width;float x=col<k?asfloat(in[(int64_t)row*k+col]):0.f;out[(int64_t)row*kp+col]=quant8(x/scale,stochastic,seed^unsigned(row*kp+col));}
}
extern "C" int quantize_matrix(int dtype,const void* in,void* out,float* scales,unsigned char* e8,int rows,int k,int kp,int ld,int mode,int is_b,int pow2,int stochastic,unsigned seed,void* stream){
    if(dtype<0||dtype>1||rows<0||k<0||kp<k||kp%128||mode<0||mode>2)return int(cudaErrorInvalidValue);if(!rows||!kp)return 0;if(!in||!out||!scales)return int(cudaErrorInvalidValue);
    int tiles=mode==0?1:mode==1?rows:(kp/128)*(is_b?(rows+127)/128:rows);cudaStream_t st=(cudaStream_t)stream;
    if(dtype==0)quantize<__nv_bfloat16><<<tiles,256,0,st>>>((const __nv_bfloat16*)in,(__nv_fp8_e4m3*)out,scales,e8,rows,k,kp,ld,mode,is_b,pow2,stochastic,seed);
    else quantize<__half><<<tiles,256,0,st>>>((const __half*)in,(__nv_fp8_e4m3*)out,scales,e8,rows,k,kp,ld,mode,is_b,pow2,stochastic,seed);return int(cudaGetLastError());
}
__global__ void upcast_e8(const unsigned char* in,float* out,int count){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)out[i]=in[i]==255?NAN:in[i]==0?0x1p-127f:__int_as_float(int(in[i])<<23);}
extern "C" int e8m0_to_float(const void* in,float*out,int count,void*stream){if(count<0)return int(cudaErrorInvalidValue);if(!count)return 0;upcast_e8<<<(count+255)/256,256,0,(cudaStream_t)stream>>>((const unsigned char*)in,out,count);return int(cudaGetLastError());}
template<class T> __global__ void paired_rotate(const T* in,T* out,int rows,int k,int kp){
    __shared__ float x[128];int row=blockIdx.x,group=blockIdx.y,d=threadIdx.x,col=group*128+d;
    float v=col<k?asfloat(in[(int64_t)row*k+col]):0;unsigned hash=rng(d+12345u);x[d]=(hash&1)?v:-v;__syncthreads();
    for(int width=1;width<128;width*=2){float own=x[d],other=x[d^width];__syncthreads();x[d]=(d&width)?other-own:own+other;__syncthreads();}
    out[(int64_t)row*kp+col]=T(x[d]*0.08838834764831844f);
}
extern "C" int hadamard_matrix(int dtype,const void* in,void*out,int rows,int k,int kp,void*stream){
    if(dtype<0||dtype>1||rows<0||k<0||kp<k||kp%128)return int(cudaErrorInvalidValue);if(!rows||!kp)return 0;dim3 grid(rows,kp/128);cudaStream_t st=(cudaStream_t)stream;
    if(dtype==0)paired_rotate<__nv_bfloat16><<<grid,128,0,st>>>((const __nv_bfloat16*)in,(__nv_bfloat16*)out,rows,k,kp);else paired_rotate<__half><<<grid,128,0,st>>>((const __half*)in,(__half*)out,rows,k,kp);return int(cudaGetLastError());
}
