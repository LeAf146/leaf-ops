#include "../step06_quant_precision/operator.cu"
#include "../common/fp8.cuh"
// A full16x128 output tile stays on chip until amax and FP8 stochastic
// epilogue. Bias is added before scaling; no BF16 output roundtrip exists.
__global__ void gemm_quant(Problem p,__nv_fp8_e4m3* output,float* outputscale,int ld,const float* bias,int stochastic,unsigned seed){
    __shared__ float values[16][128];int lane=threadIdx.x%32,warp=threadIdx.x/32,g=lane/4,t=lane%4;
    int tm=blockIdx.x,tn=blockIdx.y,row=tm*16+g;float accum[4][4]={};
    for(int kb=0;kb<p.kp;kb+=128){float parts[4][4]={};
#pragma unroll
        for(int sub=0;sub<4;sub++){
#pragma unroll
            for(int kk=0;kk<128;kk+=32){int k=kb+kk+t*4;unsigned a0=load4(p.a,row,p.m,k,p.kp),a1=load4(p.a,row+8,p.m,k,p.kp),a2=load4(p.a,row,p.m,k+16,p.kp),a3=load4(p.a,row+8,p.m,k+16,p.kp);int br=tn*128+sub*32+warp*8+g;unsigned b0=load4(p.b,br,p.n,k,p.kp),b1=load4(p.b,br,p.n,k+16,p.kp);mma_fp8(parts[sub],a0,a1,a2,a3,b0,b1);}
            int col=tn*128+sub*32+warp*8+t*2;float s0=row<p.m?scale_a(p,row,kb/128)*scale_b(p,col,kb/128):0,s1=row+8<p.m?scale_a(p,row+8,kb/128)*scale_b(p,col,kb/128):0;
            accum[sub][0]=fmaf(parts[sub][0],s0,accum[sub][0]);accum[sub][1]=fmaf(parts[sub][1],s0,accum[sub][1]);accum[sub][2]=fmaf(parts[sub][2],s1,accum[sub][2]);accum[sub][3]=fmaf(parts[sub][3],s1,accum[sub][3]);
        }
    }
    for(int sub=0;sub<4;sub++)for(int j=0;j<4;j++){int r=g+(j/2)*8,c=sub*32+warp*8+t*2+j%2;int actual=tn*128+c;values[r][c]=actual<p.n?accum[sub][j]+(bias?bias[actual]:0.f):0.f;}__syncthreads();
    for(int r=warp;r<16;r+=4){int actualrow=tm*16+r;if(actualrow>=p.m)continue;float x[4],mx=0;
#pragma unroll
        for(int j=0;j<4;j++){x[j]=values[r][lane+j*32];mx=fmaxf(mx,fabsf(x[j]));}
        for(int off=16;off;off>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off));float scale=fmaxf(mx/448.f,1e-12f);if(!lane)outputscale[tn*ld+actualrow]=scale;
#pragma unroll
        for(int j=0;j<4;j++){int col=tn*128+lane+j*32;int64_t i=int64_t(actualrow)*p.np+col;output[i]=quant8(x[j]/scale,stochastic,seed^unsigned(i));}
    }
}
extern "C" int fp8_gemm_quant(const void*a,const void*b,const float*sa,const float*sb,void*out,float*outscale,const float*bias,int m,int n,int k,int kp,int np,int ald,int bld,int outld,int stochastic,unsigned seed,void*stream){
    if(m<0||n<0||k<0||kp<k||kp%128||np<n||np%128||ald<m||bld<(n+127)/128||outld<m)return int(cudaErrorInvalidValue);if(!m||!n)return 0;if(!a||!b||!sa||!sb||!out||!outscale)return int(cudaErrorInvalidValue);
    Problem p{(const __nv_fp8_e4m3*)a,(const __nv_fp8_e4m3*)b,sa,sb,nullptr,m,n,k,kp,np,ald,bld,2,0};gemm_quant<<<dim3((m+15)/16,(n+127)/128),128,0,(cudaStream_t)stream>>>(p,(__nv_fp8_e4m3*)out,outscale,outld,bias,stochastic,seed);return int(cudaGetLastError());
}
