#define BACKWARD_MODE 0
#define attention_backward baseline_backward_private
#include "../common/backward.cuh"
#undef attention_backward
#include <cooperative_groups.h>
namespace cg=cooperative_groups;
// Two CTAs compute adjacent key contributions. Distributed shared memory
// combines their dQ locally; rank0 emits one atomic instead of two. This is
// native block-cluster cooperation; it is not claimed to be a tcgen05 GEMM.
template<class T> __global__ __cluster_dims__(2,1,1) void cluster_pair(Args a,const float* prob,const float* gradout,const float* ds,float* dq,float* dk,float* dv){
    cg::cluster_group cluster=cg::this_cluster();int rank=cluster.block_rank(),row=blockIdx.y,key=(blockIdx.x/2)*2+rank,d=threadIdx.x;
    int i=row%a.M,h=(row/a.M)%a.H,b=row/(a.M*a.H);__shared__ float query[256];float contribution=0;
    if(key<a.N&&d<a.D){float s=ds[int64_t(row)*a.N+key];contribution=s*as_float(((const T*)a.k)[kvbase(a,b,h,key)+d]);atomicAdd(dk+kvbase(a,b,h,key)+d,s*as_float(((const T*)a.q)[qbase(a,b,h,i)+d]));atomicAdd(dv+kvbase(a,b,h,key)+d,prob[int64_t(row)*a.N+key]*gradout[qbase(a,b,h,i)+d]);}
    query[d]=contribution;cluster.sync();
    if(rank==0&&d<a.D){float* partner=cluster.map_shared_rank(query,1);atomicAdd(dq+qbase(a,b,h,i)+d,query[d]+partner[d]);}
    cluster.sync();
}
extern "C" int attention_backward(int dtype,Args a,const float* prob,const float* go,float* ds,float* dq,float* dk,float* dv,void* stream){
    if(dtype<1||dtype>2||a.B<0||a.M<0||a.N<0||a.D<1||a.D>256||a.H<1||a.Hk<1||a.H%a.Hk)return int(cudaErrorInvalidValue);
    if(!a.B||!a.M)return 0;cudaDeviceProp p{};cudaGetDeviceProperties(&p,0);if(p.major!=10)return int(cudaErrorNotSupported);
    if(!a.N){cudaMemsetAsync(dq,0,size_t(a.B)*a.H*a.M*a.D*4,(cudaStream_t)stream);return int(cudaGetLastError());}
    if(!prob||!go||!ds||!dq||!dk||!dv)return int(cudaErrorInvalidValue);cudaStream_t st=(cudaStream_t)stream;int rows=a.B*a.H*a.M;
    cudaMemsetAsync(dq,0,size_t(rows)*a.D*4,st);cudaMemsetAsync(dk,0,size_t(a.B)*a.Hk*a.N*a.D*4,st);cudaMemsetAsync(dv,0,size_t(a.B)*a.Hk*a.N*a.D*4,st);
#define RUN(T) coefficients<T><<<dim3(rows,a.N),256,0,st>>>(a,prob,go,ds);cluster_pair<T><<<dim3(((a.N+1)/2)*2,rows),256,0,st>>>(a,prob,go,ds,dq,dk,dv)
    if(dtype==1){RUN(__half);}else{RUN(__nv_bfloat16);}
#undef RUN
    return int(cudaGetLastError());
}
