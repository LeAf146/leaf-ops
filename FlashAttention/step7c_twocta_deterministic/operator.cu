#include "../common/attention.cuh"
// This is the explicit two-CTA split-K algorithmic comparison. It is NOT
// Blackwell's cooperative 2-SM MMA, which has a separate architecture stage.
__device__ float block_reduce(float x,float* sm){
    for(int k=16;k;k>>=1)x+=__shfl_xor_sync(0xffffffff,x,k);
    if(threadIdx.x%32==0)sm[threadIdx.x/32]=x;__syncthreads();
    if(threadIdx.x==0)sm[0]=sm[0]+sm[1]+sm[2]+sm[3];__syncthreads();return sm[0];
}
template<class T> __global__ void split_partial(Args a,float* partial,float* stats){
    int row=blockIdx.x,i=row%a.M,h=(row/a.M)%a.H,b=row/(a.M*a.H),split=blockIdx.y;
    int begin=split*(a.N/2),end=split==0?a.N/2:a.N,tid=threadIdx.x;
    __shared__ float sm[4],state[4];float output[2]={0,0};
    if(!tid){state[0]=-INFINITY;state[1]=0;}__syncthreads();
    for(int key=begin;key<end;key++){
        float dot=0;
#pragma unroll
        for(int k=0;k<2;k++){int d=tid+k*128;if(d<a.D)dot=fmaf(as_float(((const T*)a.q)[qbase(a,b,h,i)+d]),as_float(((const T*)a.k)[kvbase(a,b,h,key)+d]),dot);}
        dot=block_reduce(dot,sm);
        if(!tid){float s=valid(a,b,i,key)?dot*a.scale:-INFINITY,next=fmaxf(state[0],s);state[2]=isfinite(state[0])?expf(state[0]-next):0;state[3]=isfinite(s)?expf(s-next):0;state[1]=state[1]*state[2]+state[3];state[0]=next;}__syncthreads();
#pragma unroll
        for(int k=0;k<2;k++){int d=tid+k*128;if(d<a.D)output[k]=output[k]*state[2]+state[3]*as_float(((const T*)a.v)[kvbase(a,b,h,key)+d]);}
        __syncthreads();
    }
#pragma unroll
    for(int k=0;k<2;k++){int d=tid+k*128;if(d<a.D)partial[(int64_t(row)*2+split)*a.D+d]=output[k];}
    if(!tid){stats[(row*2+split)*2]=state[0];stats[(row*2+split)*2+1]=state[1];}
}
__global__ void merge_partial(Args a,const float* partial,const float* stats){
    int row=blockIdx.x,d=threadIdx.x;float m0=stats[row*4],l0=stats[row*4+1],m1=stats[row*4+2],l1=stats[row*4+3],maximum=fmaxf(m0,m1);
    float w0=isfinite(m0)?expf(m0-maximum):0,w1=isfinite(m1)?expf(m1-maximum):0,denom=l0*w0+l1*w1;
    if(d<a.D)a.out[int64_t(row)*a.D+d]=denom?(partial[(int64_t(row)*2)*a.D+d]*w0+partial[(int64_t(row)*2+1)*a.D+d]*w1)/denom:0;
}
extern "C" int split_attention(int dtype,Args a,float* partial,float* stats,void* stream){
    if(dtype<1||dtype>2||a.B<0||a.H<1||a.Hk<1||a.H%a.Hk||a.M<0||a.N<0||a.D<1||a.D>256)return int(cudaErrorInvalidValue);
    int rows=a.B*a.H*a.M;if(!rows)return 0;if(!partial||!stats||!a.q||!a.k||!a.v||!a.out)return int(cudaErrorInvalidValue);
    dim3 grid(rows,2);cudaStream_t st=(cudaStream_t)stream;
    if(dtype==1)split_partial<__half><<<grid,128,0,st>>>(a,partial,stats);else split_partial<__nv_bfloat16><<<grid,128,0,st>>>(a,partial,stats);
    merge_partial<<<rows,256,0,st>>>(a,partial,stats);return int(cudaGetLastError());
}
