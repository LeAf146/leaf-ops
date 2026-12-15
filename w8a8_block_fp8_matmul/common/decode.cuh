#pragma once
#include "fp8.cuh"
// Decode M<=8: one warp owns one output column. Each weight is loaded once
// per K segment and reused across every live query row before the next load.
__global__ void decode_weight_reuse(Problem p,const float* bias,int activation){
    int col=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(col>=p.n)return;float result[8]={};
    for(int kb=0;kb<p.kp;kb+=128){float partial[8]={};
#pragma unroll
        for(int j=0;j<4;j++){int k=kb+lane+j*32;float bv=float(p.b[int64_t(col)*p.kp+k]);
#pragma unroll
            for(int row=0;row<8;row++)if(row<p.m)partial[row]=fmaf(float(p.a[int64_t(row)*p.kp+k]),bv,partial[row]);
        }
#pragma unroll
        for(int row=0;row<8;row++)if(row<p.m){float v=partial[row];for(int off=16;off;off>>=1)v+=__shfl_xor_sync(0xffffffff,v,off);result[row]=fmaf(v,scale_a(p,row,kb/128)*scale_b(p,col,kb/128),result[row]);}
    }
    if(!lane)for(int row=0;row<p.m;row++){float v=result[row]+(bias?bias[col]:0.f);if(activation==1)v=fmaxf(v,0.f);if(activation==2)v=v/(1.f+expf(-v));if(p.output_dtype)((__half*)p.c)[row*p.n+col]=__float2half(v);else((__nv_bfloat16*)p.c)[row*p.n+col]=__float2bfloat16(v);}
}
inline int launch_decode(Problem p,const float* bias,int act,cudaStream_t stream){if(p.m>8||p.kp%128)return int(cudaErrorInvalidValue);decode_weight_reuse<<<(p.n+3)/4,128,0,stream>>>(p,bias,act);return int(cudaGetLastError());}
