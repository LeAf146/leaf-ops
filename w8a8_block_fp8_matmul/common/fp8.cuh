#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <stdint.h>

// A[M,Kp], B[Np,Kp] (column-major logical KxN), C[M,N].
// Scale mode 0=tensor, 1=row/channel, 2=A[Mpad,Kgroups] column-major;
// B[Nblocks,Kgroups] column-major. All padded entries are zero.
#include <cuda_fp16.h>
struct Problem {
 const __nv_fp8_e4m3 *a,*b; const float *sa,*sb; void* c;
 int m,n,k,kp,np,ald,bld; int mode; int output_dtype;
};
inline int ceildiv(int x,int y){return (x+y-1)/y;}
__device__ inline float scale_a(const Problem& p,int r,int g){return p.sa[p.mode==0?0:p.mode==1?r:g*p.ald+r];}
__device__ inline float scale_b(const Problem& p,int c,int g){return p.sb[p.mode==0?0:p.mode==1?c:g*p.bld+c/128];}
__device__ inline void mma_fp8(float (&d)[4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
#if __CUDA_ARCH__ >= 890
 asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#endif
}
__device__ inline uint32_t load4(const __nv_fp8_e4m3* ptr,int row,int rows,int col,int stride){
 return row<rows?*reinterpret_cast<const uint32_t*>(ptr+(size_t)row*stride+col):0;
}
// Real SM89 native FP8 MMA. Promotion after exactly 128 K, never after whole K.
// PERSIST fixes grid size and loops tiles. SWIZZLE groups M to reuse B in L2.
template<bool PROMOTE,bool PERSIST=false,bool SWIZZLE=false>
__global__ void native_fp8(Problem p,int tiles_m,int tiles_n,const float* bias,int activation){
 int lane=threadIdx.x&31, warp=threadIdx.x>>5;
 int group=lane>>2, tid=lane&3;
 int total=tiles_m*tiles_n;
 for(int tile=blockIdx.x;tile<total;tile+=PERSIST?gridDim.x:total){
  int tm=tile/tiles_n, tn=tile%tiles_n;
  if constexpr(SWIZZLE){
   int group_id=tile/(8*tiles_n), first=group_id*8;
   int height=min(8,tiles_m-first), local=tile-group_id*8*tiles_n;
   tm=first+local%height; tn=local/height;
  }
  int row=tm*16+group,col=tn*32+warp*8+tid*2;
  float accum[4]={0,0,0,0};
  for(int kb=0;kb<p.kp;kb+=PROMOTE?128:p.kp){
   float part[4]={0,0,0,0};
   int kend=PROMOTE?min(kb+128,p.kp):p.kp;
   for(int kk=kb;kk<kend;kk+=32){
    int k=kk+tid*4;
    uint32_t a0=load4(p.a,row,p.m,k,p.kp),a1=load4(p.a,row+8,p.m,k,p.kp);
    uint32_t a2=load4(p.a,row,p.m,k+16,p.kp),a3=load4(p.a,row+8,p.m,k+16,p.kp);
    int brow=tn*32+warp*8+group;
    uint32_t b0=load4(p.b,brow,p.n,k,p.kp),b1=load4(p.b,brow,p.n,k+16,p.kp);
    mma_fp8(part,a0,a1,a2,a3,b0,b1);
   }
   if constexpr(PROMOTE){
    int sg=kb/128;
    float s0=row<p.m?scale_a(p,row,sg)*scale_b(p,col,sg):0;
    float s1=row+8<p.m?scale_a(p,row+8,sg)*scale_b(p,col,sg):0;
    // Independent FFMA promotion chains permit compiler instruction interleave.
    accum[0]=fmaf(part[0],s0,accum[0]); accum[1]=fmaf(part[1],s0,accum[1]);
    accum[2]=fmaf(part[2],s1,accum[2]); accum[3]=fmaf(part[3],s1,accum[3]);
   }else{
    for(int j=0;j<4;j++)accum[j]=part[j];
   }
  }
  for(int j=0;j<4;j++){
   int r=row+(j/2)*8,c=col+j%2;
   if(r<p.m&&c<p.n){
    float v=accum[j];
    if constexpr(!PROMOTE)v*=scale_a(p,r,0)*scale_b(p,c,0);
    if(bias)v+=bias[c];
    if(activation==1)v=fmaxf(v,0.f);
    if(activation==2)v=v/(1.f+expf(-v));
    if(p.output_dtype==0)((__nv_bfloat16*)p.c)[(size_t)r*p.n+c]=__float2bfloat16(v);else ((__half*)p.c)[(size_t)r*p.n+c]=__float2half(v);
   }
  }
 }
}

__global__ void dequant_a(Problem p,__nv_bfloat16* out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<p.m*p.kp){int r=i/p.kp,k=i%p.kp;out[i]=__float2bfloat16(float(p.a[i])*scale_a(p,r,k/128));}}
__global__ void dequant_b(Problem p,__nv_bfloat16* out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<p.n*p.kp){int r=i/p.kp,k=i%p.kp;out[i]=__float2bfloat16(float(p.b[i])*scale_b(p,r,k/128));}}

inline int launch_native(Problem p,int variant,const float*bias=nullptr,int act=0,cudaStream_t stream=nullptr){
 if(p.m==0||p.n==0)return 0;
 int tm=ceildiv(p.m,16),tn=ceildiv(p.n,32),grid=tm*tn;
 if(variant==4||variant==5){int dev;cudaGetDevice(&dev);cudaDeviceProp props;cudaGetDeviceProperties(&props,dev);grid=min(grid,props.multiProcessorCount*2);}
 if(variant==4)native_fp8<true,true,false><<<grid,128,0,stream>>>(p,tm,tn,bias,act);
 else if(variant==5)native_fp8<true,true,true><<<grid,128,0,stream>>>(p,tm,tn,bias,act);
 else if(p.mode==2)native_fp8<true><<<grid,128,0,stream>>>(p,tm,tn,bias,act);
 else native_fp8<false><<<grid,128,0,stream>>>(p,tm,tn,bias,act);
 return int(cudaGetLastError());
}
