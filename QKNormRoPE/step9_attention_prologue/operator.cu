#include "../common/kernels.cuh"
using namespace qkr;
namespace wmma=nvcuda::wmma;
// Fuses per-head normalization and RoPE into attention's Q/K prologue. Neither
// normalized Q nor K is stored globally. A warp MMA consumes shared Q/K tiles;
// softmax is online and output accumulation is FP32. The duplicated tile is a
// pedagogical single-query WMMA mapping, not a production FlashAttention tile.
template<class T,bool INTERLEAVE> __global__ void attention(Args a,Params p,T* out,int causal){
    __shared__ T qrow[256],krow[256],norm[256];__shared__ float tmp[32],values[256];
    __shared__ __align__(32) T atile[256],btile[256];__shared__ __align__(32) float scores[256];
    __shared__ float state[4];
    int token=blockIdx.x,head=blockIdx.y,j=threadIdx.x,kvhead=head/(p.Hq/p.Hk);p.interleave=INTERLEAVE;
    float q=j<p.D?source<T>(a,p,token,head,j):0.f;
    float sum=canonical_sumsq(q,p.D,values,tmp);
    if(j<p.D)norm[j]=cv<T>(q*rsqrtf(sum/p.D+p.eps)*weight<T>(a,p,head,j));__syncthreads();
    if(j<p.D){int partner=j<p.R?partner_index(p,j):j;qrow[j]=rotate<T>(f(norm[j]),f(norm[partner]),a,p,token,j);}__syncthreads();
    if(causal&4){if(j<p.D)((T*)a.scratch)[(token*p.Hq+head)*p.D+j]=qrow[j];return;}
    if(!j){state[0]=-INFINITY;state[1]=0.f;}__syncthreads();float output=0.f;
    int end=(causal&1)?token+1:p.T;
    for(int key=0;key<end;key++){
        float k=j<p.D?source<T>(a,p,key,p.Hq+kvhead,j):0.f;float ss=canonical_sumsq(k,p.D,values,tmp);
        if(j<p.D)norm[j]=cv<T>(k*rsqrtf(ss/p.D+p.eps)*weight<T>(a,p,p.Hq+kvhead,j));__syncthreads();
        if(j<p.D){int partner=j<p.R?partner_index(p,j):j;krow[j]=rotate<T>(f(norm[j]),f(norm[partner]),a,p,key,j);}__syncthreads();
        wmma::fragment<wmma::accumulator,16,16,16,float> accumulator;
        if(j<32)wmma::fill_fragment(accumulator,0.f);
        for(int kb=0;kb<p.D;kb+=16){
            atile[j]=qrow[kb+j%16];btile[j]=krow[kb+j%16];__syncthreads();
            if(j<32){
                wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::col_major> ka;
                wmma::load_matrix_sync(qa,atile,16);wmma::load_matrix_sync(ka,btile,16);wmma::mma_sync(accumulator,qa,ka,accumulator);
            }
            __syncthreads();
        }
        if(j<32)wmma::store_matrix_sync(scores,accumulator,16,wmma::mem_row_major);__syncthreads();
        if(!j){if(causal&2)((float*)a.scratch)[(token*p.Hq+head)*p.T+key]=scores[0];float score=scores[0]*rsqrtf(float(p.D)),next=fmaxf(state[0],score);state[2]=isinf(state[0])?0.f:expf(state[0]-next);state[3]=expf(score-next);state[1]=state[1]*state[2]+state[3];state[0]=next;}__syncthreads();
        if(j<p.D){float v=f(((const T*)a.input)[key*p.stride+p.voff+kvhead*p.D+j]);output=output*state[2]+state[3]*v;}__syncthreads();
    }
    if(j<p.D)out[(token*p.Hq+head)*p.D+j]=cv<T>(output/state[1]);
}
extern "C" int qkr_attention(int dtype,Args a,Params p,void* output,int causal,void* stream){
    if(dtype<0||dtype>1||p.T<0||p.T>4096||p.Hq<1||p.Hk<1||p.Hq%p.Hk||(p.D!=64&&p.D!=128&&p.D!=256)||p.R<0||p.R>p.D||p.R%2)return int(cudaErrorInvalidValue);
    if(!p.T)return 0;if(!a.input||!a.qw||!a.kw||(!a.cs&&p.R)||!output)return int(cudaErrorInvalidValue);
    cudaStream_t st=static_cast<cudaStream_t>(stream);dim3 grid(p.T,p.Hq);
#define RUN(T) if(p.interleave)attention<T,true><<<grid,256,0,st>>>(a,p,(T*)output,causal);else attention<T,false><<<grid,256,0,st>>>(a,p,(T*)output,causal)
    if(dtype==0){RUN(__half);}else{RUN(__nv_bfloat16);}
#undef RUN
    return int(cudaGetLastError());
}
