#pragma once
#include "fp8.cuh"
__device__ void copy16(void* dst,const void* src,bool valid){unsigned address=(unsigned)__cvta_generic_to_shared(dst);asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(address),"l"(src),"r"(valid?16:0):"memory");}
__device__ void load_tiles(Problem p,unsigned char* shared,int tm,int tn,int kb){
    for(int i=threadIdx.x;i<48*8;i+=128){int row=i/8,col=(i%8)*16;bool arow=row<16;int actual=arow?tm*16+row:tn*32+row-16;bool valid=actual<(arow?p.m:p.n);const __nv_fp8_e4m3* base=arow?p.a:p.b;copy16(shared+row*128+col,valid?base+int64_t(actual)*p.kp+kb+col:base,valid);}
    asm volatile("cp.async.commit_group;":::"memory");
}
__global__ void async_promote(Problem p,int tiles_m,int tiles_n,const float* bias,int activation){
    __shared__ __align__(16) unsigned char stages[2][48*128];int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
    int total=tiles_m*tiles_n;
    for(int tile=blockIdx.x;tile<total;tile+=gridDim.x){
        int group=tile/(8*tiles_n),first=group*8,height=min(8,tiles_m-first),local=tile-group*8*tiles_n;int tm=first+local%height,tn=local/height;
        int row=tm*16+g,col=tn*32+warp*8+t*2;float accum[4]={};load_tiles(p,stages[0],tm,tn,0);
        for(int kb=0;kb<p.kp;kb+=128){
            int buffer=(kb/128)&1;asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();
            if(kb+128<p.kp)load_tiles(p,stages[1-buffer],tm,tn,kb+128);
            auto a=stages[buffer];auto b=a+16*128;float part[4]={};
#pragma unroll
            for(int kk=0;kk<128;kk+=32){int k=kk+t*4;
                unsigned a0=*(unsigned*)(a+g*128+k),a1=*(unsigned*)(a+(g+8)*128+k),a2=*(unsigned*)(a+g*128+k+16),a3=*(unsigned*)(a+(g+8)*128+k+16);
                unsigned b0=*(unsigned*)(b+(warp*8+g)*128+k),b1=*(unsigned*)(b+(warp*8+g)*128+k+16);mma_fp8(part,a0,a1,a2,a3,b0,b1);
            }
            float s0=row<p.m?scale_a(p,row,kb/128)*scale_b(p,col,kb/128):0,s1=row+8<p.m?scale_a(p,row+8,kb/128)*scale_b(p,col,kb/128):0;
            accum[0]=fmaf(part[0],s0,accum[0]);accum[1]=fmaf(part[1],s0,accum[1]);accum[2]=fmaf(part[2],s1,accum[2]);accum[3]=fmaf(part[3],s1,accum[3]);__syncthreads();
        }
        for(int j=0;j<4;j++){int r=row+(j/2)*8,c=col+j%2;if(r<p.m&&c<p.n){float x=accum[j]+(bias?bias[c]:0.f);if(activation==1)x=fmaxf(x,0.f);if(activation==2)x=x/(1.f+expf(-x));if(p.output_dtype)((__half*)p.c)[int64_t(r)*p.n+c]=__float2half(x);else((__nv_bfloat16*)p.c)[int64_t(r)*p.n+c]=__float2bfloat16(x);}}
        __syncthreads();
    }
}
inline int launch_async(Problem p,const float*bias,int activation,cudaStream_t stream){
    if(p.kp%128||reinterpret_cast<uintptr_t>(p.a)%16||reinterpret_cast<uintptr_t>(p.b)%16)return int(cudaErrorInvalidValue);int tm=ceildiv(p.m,16),tn=ceildiv(p.n,32);cudaDeviceProp prop{};cudaGetDeviceProperties(&prop,0);int grid=min(tm*tn,prop.multiProcessorCount*2);
    async_promote<<<grid,128,0,stream>>>(p,tm,tn,bias,activation);return int(cudaGetLastError());
}
