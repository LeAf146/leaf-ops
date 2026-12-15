#include "fp8.cuh"
#if STAGE_VARIANT == 9
#include "async.cuh"
#elif STAGE_VARIANT == 17
#include "decode.cuh"
#endif
__global__ void baseline_epilogue(const float* accum,void* output,const float* bias,int elements,int n,int dtype,int act){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=elements)return;
 float v=accum?accum[i]:0.f;if(bias)v+=bias[i%n];if(act==1)v=fmaxf(v,0.f);if(act==2)v=v/(1.f+expf(-v));if(dtype)((__half*)output)[i]=__float2half(v);else((__nv_bfloat16*)output)[i]=__float2bfloat16(v);
}
extern "C" int create_blas(void** handle){return int(cublasCreate((cublasHandle_t*)handle));}
extern "C" int destroy_blas(void* handle){return int(cublasDestroy((cublasHandle_t)handle));}
extern "C" int run_gemm(const void*a,const void*b,const float*sa,const float*sb,void*c,int m,int n,int k,int kp,int np,int ald,int bld,int mode,int dtype,const float*bias,int act,void*da,void*db,void*dc,void*handle,void*stream){
 if(m<0||n<0||k<0||kp<k||kp%32||np<n||mode<0||mode>2||dtype<0||dtype>1||act<0||act>2)return int(cudaErrorInvalidValue);
 if(!m||!n)return 0;if(!c)return int(cudaErrorInvalidValue);
 if(mode==2&&(ald<m||bld<(n+127)/128))return int(cudaErrorInvalidValue);
 if(kp&&(!a||!b||!sa||!sb||reinterpret_cast<uintptr_t>(a)%4||reinterpret_cast<uintptr_t>(b)%4))return int(cudaErrorInvalidValue);
 cudaStream_t st=(cudaStream_t)stream;
 if(!k){baseline_epilogue<<<ceildiv(m*n,256),256,0,st>>>(nullptr,c,bias,m*n,n,dtype,act);return int(cudaGetLastError());}
#if STAGE_VARIANT == 1
 if(mode!=0)return int(cudaErrorInvalidValue);
#elif STAGE_VARIANT == 2
 if(mode!=1)return int(cudaErrorInvalidValue);
#elif STAGE_VARIANT >= 3
 if(mode!=2)return int(cudaErrorInvalidValue);
#endif
 Problem p{(const __nv_fp8_e4m3*)a,(const __nv_fp8_e4m3*)b,sa,sb,c,m,n,k,kp,np,ald,bld,mode,dtype};
#if STAGE_VARIANT == 17
 return launch_decode(p,bias,act,st);
#elif STAGE_VARIANT == 9
 return launch_async(p,bias,act,st);
#elif STAGE_VARIANT != 0
 return launch_native(p,STAGE_VARIANT,bias,act,st);
#else
 if(!da||!db||!dc||!handle)return int(cudaErrorInvalidValue);
 dequant_a<<<ceildiv(m*kp,256),256,0,st>>>(p,(__nv_bfloat16*)da);dequant_b<<<ceildiv(n*kp,256),256,0,st>>>(p,(__nv_bfloat16*)db);
 auto h=(cublasHandle_t)handle;auto status=cublasSetMathMode(h,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);if(status!=CUBLAS_STATUS_SUCCESS)return 1100+int(status);status=cublasSetStream(h,st);if(status!=CUBLAS_STATUS_SUCCESS)return 1200+int(status);
 float alpha=1,beta=0;
 status=cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,kp,&alpha,db,CUDA_R_16BF,kp,da,CUDA_R_16BF,kp,&beta,dc,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
 if(status!=CUBLAS_STATUS_SUCCESS)return 1300+int(status);
 baseline_epilogue<<<ceildiv(m*n,256),256,0,st>>>((const float*)dc,c,bias,m*n,n,dtype,act);
 return int(cudaGetLastError());
#endif
}
