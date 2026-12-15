#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
__device__ float number(__half x){return __half2float(x);}__device__ float number(__nv_bfloat16 x){return __bfloat162float(x);}
__device__ float fp4_value(int code){const float vals[8]={0,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};return (code&8)?-vals[code&7]:vals[code&7];}
__device__ int fp4_nearest(float x){float mag=fminf(fabsf(x),6.f),best=1e30f;int code=0;for(int i=0;i<8;i++){float dist=fabsf(mag-fp4_value(i));if(dist<best||(dist==best&&(i&1)==0)){best=dist;code=i;}}return code|(signbit(x)?8:0);}
template<class T> __global__ void tensor_amax(const T* input,float* global,int count){__shared__ float red[256];float maxval=0;for(int i=threadIdx.x;i<count;i+=256)maxval=fmaxf(maxval,fabsf(number(input[i])));red[threadIdx.x]=maxval;__syncthreads();for(int d=128;d;d>>=1){if(threadIdx.x<d)red[threadIdx.x]=fmaxf(red[threadIdx.x],red[threadIdx.x+d]);__syncthreads();}if(!threadIdx.x)*global=fmaxf(red[0]/(6.f*448.f),1e-12f);}
template<class T> __global__ void nvfp4_pack(const T* input,unsigned char* packed,__nv_fp8_e4m3* scale,const float* global,int rows,int k,int kp){
    int row=blockIdx.x,group=blockIdx.y,lane=threadIdx.x,col=group*16+lane;__shared__ float values[16];float x=col<k?number(input[row*k+col]):0;values[lane]=fabsf(x);__syncthreads();for(int d=8;d;d>>=1){if(lane<d)values[lane]=fmaxf(values[lane],values[lane+d]);__syncthreads();}
    __nv_fp8_e4m3 bs(fmaxf(values[0]/(6.f*global[0]),0.001953125f));if(!lane)scale[row*(kp/16)+group]=bs;float s=float(bs)*global[0];int code=fp4_nearest(x/s);__syncthreads();values[lane]=code;__syncthreads();if(lane<8)packed[row*(kp/2)+group*8+lane]=(int(values[lane*2])&15)|((int(values[lane*2+1])&15)<<4);
}
__global__ void nvfp4_decode(const unsigned char* input,const __nv_fp8_e4m3* bs,const float* global,float* output,int rows,int kp){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<rows*kp){unsigned byte=input[i/2];int code=i%2?byte>>4:byte&15;output[i]=fp4_value(code)*float(bs[i/16])*global[0];}}
extern "C" int quant_nvfp4(int dtype,const void* input,void* packed,void* blockscale,float* global,int rows,int k,int kp,void*stream){if(dtype<0||dtype>1||rows<0||k<0||kp<k||kp%16)return int(cudaErrorInvalidValue);if(!rows||!kp)return 0;if(!input||!packed||!blockscale||!global)return int(cudaErrorInvalidValue);cudaStream_t st=(cudaStream_t)stream;
#define RUN(T) tensor_amax<T><<<1,256,0,st>>>((const T*)input,global,rows*k);nvfp4_pack<T><<<dim3(rows,kp/16),16,0,st>>>((const T*)input,(unsigned char*)packed,(__nv_fp8_e4m3*)blockscale,global,rows,k,kp)
    if(dtype==0){RUN(__nv_bfloat16);}else{RUN(__half);}
#undef RUN
    return int(cudaGetLastError());
}
extern "C" int dequant_nvfp4(const void* input,const void* blockscale,const float* global,float* output,int rows,int kp,void*stream){if(rows<0||kp%16)return int(cudaErrorInvalidValue);if(!rows||!kp)return 0;nvfp4_decode<<<(rows*kp+255)/256,256,0,(cudaStream_t)stream>>>((const unsigned char*)input,(const __nv_fp8_e4m3*)blockscale,global,output,rows,kp);return int(cudaGetLastError());}
