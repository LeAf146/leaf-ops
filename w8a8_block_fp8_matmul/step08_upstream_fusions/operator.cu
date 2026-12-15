#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
__device__ float num(__half x){return __half2float(x);}__device__ float num(__nv_bfloat16 x){return __bfloat162float(x);}
__device__ float sum128(float x,float* red){for(int w=16;w;w>>=1)x+=__shfl_xor_sync(0xffffffff,x,w);if(threadIdx.x%32==0)red[threadIdx.x/32]=x;__syncthreads();if(!threadIdx.x)red[0]=red[0]+red[1]+red[2]+red[3];__syncthreads();float result=red[0];__syncthreads();return result;}
// Each warp owns one 1x128 scale. Physical scales[group*ld+row] are MN-major.
__device__ void quant_shared(const float* values,__nv_fp8_e4m3* out,float* scales,int row,int d,int kp,int ld){
    int lane=threadIdx.x%32,warp=threadIdx.x/32,warps=blockDim.x/32;
    for(int group=warp;group<kp/128;group+=warps){float x[4],mx=0;
#pragma unroll
        for(int k=0;k<4;k++){int col=group*128+lane+k*32;x[k]=col<d?values[col]:0;mx=fmaxf(mx,fabsf(x[k]));}
        for(int w=16;w;w>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,w));float scale=fmaxf(mx/448.f,1e-12f);if(!lane)scales[group*ld+row]=scale;
#pragma unroll
        for(int k=0;k<4;k++)out[int64_t(row)*kp+group*128+lane+k*32]=__nv_fp8_e4m3(x[k]/scale);
    }
}
template<class T> __device__ void rotate_upstream(float* values,int d,int kp){
    for(int group=0;group<kp/128;group++){
        int lane=threadIdx.x,col=group*128+lane;unsigned h=lane+12345u;h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;h^=h>>16;
        values[col]=col<d?values[col]*((h&1)?1.f:-1.f):0.f;__syncthreads();
        for(int width=1;width<128;width*=2){float own=values[col],other=values[group*128+(lane^width)];__syncthreads();values[col]=(lane&width)?other-own:own+other;__syncthreads();}
        values[col]=num(T(values[col]*0.08838834764831844f));__syncthreads();
    }
}
template<class T,bool RMS> __global__ void fused_element(const T* x,T* residual,const T* gamma,const T* gate,__nv_fp8_e4m3* out,float* scale,int m,int d,int kp,int ld,float eps){
    extern __shared__ float values[];__shared__ float red[4];int row=blockIdx.x;float ss=0;
    for(int col=threadIdx.x;col<d;col+=128){float v=num(x[int64_t(row)*d+col]);if constexpr(RMS){v=num(T(v+(residual?num(residual[int64_t(row)*d+col]):0.f)));if(residual)residual[int64_t(row)*d+col]=T(v);ss=fmaf(v,v,ss);}else{v=num(T((v/(1.f+expf(-v)))*num(gate[int64_t(row)*d+col])));}values[col]=v;}
    if constexpr(RMS){ss=sum128(ss,red);float inv=rsqrtf(ss/d+eps);for(int col=threadIdx.x;col<d;col+=128)values[col]=num(T(values[col]*inv*num(gamma[col])));}
    __syncthreads();
#ifdef UPSTREAM_ROTATE
    rotate_upstream<T>(values,d,kp);quant_shared(values,out,scale,row,kp,kp,ld);
#else
    quant_shared(values,out,scale,row,d,kp,ld);
#endif
}
extern "C" int fused_upstream_quant(int dtype,int kind,const void* x,void* residual,const void* gamma,const void* gate,void* out,float* scale,int m,int d,int kp,int ld,float eps,void*stream){
    if(dtype<0||dtype>1||kind<0||kind>1||m<0||d<1||d>8192||kp>8192||kp<d||kp%128||ld<m)return int(cudaErrorInvalidValue);if(!m)return 0;if(!x||!out||!scale||(kind==0&&!gamma)||(kind==1&&!gate))return int(cudaErrorInvalidValue);cudaStream_t st=(cudaStream_t)stream;
#define RUN(T) if(kind==0)fused_element<T,true><<<m,128,kp*4,st>>>((const T*)x,(T*)residual,(const T*)gamma,(const T*)gate,(__nv_fp8_e4m3*)out,scale,m,d,kp,ld,eps);else fused_element<T,false><<<m,128,kp*4,st>>>((const T*)x,(T*)residual,(const T*)gamma,(const T*)gate,(__nv_fp8_e4m3*)out,scale,m,d,kp,ld,eps)
    if(dtype==0){RUN(__nv_bfloat16);}else{RUN(__half);}
#undef RUN
    return int(cudaGetLastError());
}
template<class T> __global__ void attention_quant(const T* q,const T* k,const T* v,__nv_fp8_e4m3* out,float* scale,int m,int n,int d,int kp,int ld,int causal){
    int row=blockIdx.x,tid=threadIdx.x;__shared__ float red[4],state[5],values[256];float ov[2]={0,0};if(!tid){state[0]=-INFINITY;state[1]=0;}__syncthreads();
    for(int key=0;key<n;key++){
        float dot=0;for(int s=0;s<2;s++){int col=tid+s*128;if(col<d)dot=fmaf(num(q[int64_t(row)*d+col]),num(k[int64_t(key)*d+col]),dot);}
        dot=sum128(dot,red);if(!tid){float score=causal&&key>row+n-m?-INFINITY:dot*rsqrtf(float(d));float next=fmaxf(state[0],score);state[2]=isfinite(state[0])?expf(state[0]-next):0;state[3]=isfinite(score)?expf(score-next):0;state[1]=state[1]*state[2]+state[3];state[0]=next;}__syncthreads();
        for(int s=0;s<2;s++){int col=tid+s*128;if(col<d)ov[s]=fmaf(state[3],num(v[int64_t(key)*d+col]),ov[s]*state[2]);}__syncthreads();
    }
    for(int s=0;s<2;s++){int col=tid+s*128;if(col<d)values[col]=num(T(state[1]?ov[s]/state[1]:0));}__syncthreads();
#ifdef UPSTREAM_ROTATE
    rotate_upstream<T>(values,d,kp);quant_shared(values,out,scale,row,kp,kp,ld);
#else
    quant_shared(values,out,scale,row,d,kp,ld);
#endif
}
extern "C" int fused_attention_quant(int dtype,const void*q,const void*k,const void*v,void*out,float*scale,int m,int n,int d,int kp,int ld,int causal,void*stream){
    if(dtype<0||dtype>1||m<0||n<0||d<1||d>256||kp>256||kp<d||kp%128||ld<m)return int(cudaErrorInvalidValue);if(!m)return 0;
    if(!q||!out||!scale||(n&&(!k||!v)))return int(cudaErrorInvalidValue);cudaStream_t st=(cudaStream_t)stream;
    if(dtype==0)attention_quant<__nv_bfloat16><<<m,128,0,st>>>((const __nv_bfloat16*)q,(const __nv_bfloat16*)k,(const __nv_bfloat16*)v,(__nv_fp8_e4m3*)out,scale,m,n,d,kp,ld,causal);
    else attention_quant<__half><<<m,128,0,st>>>((const __half*)q,(const __half*)k,(const __half*)v,(__nv_fp8_e4m3*)out,scale,m,n,d,kp,ld,causal);return int(cudaGetLastError());
}
