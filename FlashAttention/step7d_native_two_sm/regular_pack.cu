#include "../common/attention.cuh"
#include <cuda_fp16.h>
// Embed independent regular-MHA K and V into the shared latent cache of a
// native 2-SM MLA collective: C=[K,V,0], Qlatent=[Q,0,0]. Then Q*C^T=Q*K^T,
// and columns [D,2D) of P*C equal P*V. Rope64 is zero on both sides.
__global__ void pack_mha_q(const __half* q,__half* packed,int M,int D,int start,int repeat){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=128*576)return;int r=i/576,col=i%576,source=repeat?start:start+r;packed[i]=source<M&&col<D?q[source*D+col]:__float2half(0.f);
}
__global__ void pack_mha_cache(const __half* k,const __half* v,__half* packed,int N,int D){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N*576)return;int key=i/576,col=i%576;packed[i]=col<D?k[key*D+col]:col<2*D?v[key*D+col-D]:__float2half(0.f);
}
__global__ void unpack_mha(const __half* native,__half* out,int M,int D,int start,int repeat){
    int i=blockIdx.x*blockDim.x+threadIdx.x,count=repeat?D:128*D;if(i>=count)return;int r=i/D,d=i%D;if(start+r<M)out[(start+r)*D+d]=native[r*512+D+d];
}
extern "C" int pack_regular_mha(const void*q,const void*k,const void*v,void*pq,void*pc,int M,int N,int D,int start,int repeat,void*stream){
    if(M<0||N<0||D<1||D>256||start<0)return int(cudaErrorInvalidValue);cudaStream_t st=(cudaStream_t)stream;
    pack_mha_q<<<(128*576+255)/256,256,0,st>>>((const __half*)q,(__half*)pq,M,D,start,repeat);pack_mha_cache<<<(N*576+255)/256,256,0,st>>>((const __half*)k,(const __half*)v,(__half*)pc,N,D);return int(cudaGetLastError());
}
extern "C" int unpack_regular_mha(const void*native,void*out,int M,int D,int start,int repeat,void*stream){unpack_mha<<<(128*D+255)/256,256,0,(cudaStream_t)stream>>>((const __half*)native,(__half*)out,M,D,start,repeat);return int(cudaGetLastError());}
