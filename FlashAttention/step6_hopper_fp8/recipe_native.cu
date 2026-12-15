#define main fp8_example_main
#include "runner.cu"
#undef main
#include <cuda_fp8.h>
// Scale metadata is fixed for one head until that head's launch completes.
// This teaching C ABI intentionally serializes heads/streams; no hidden race
// between metadata updates and a still-running dependent warpgroup is allowed.
__device__ const float* recipe_sq;
__device__ const float* recipe_sk;
__device__ int recipe_m,recipe_n,recipe_causal;
struct RowScaleFusion:cutlass::fmha::collective::DefaultFusion {
  template<class A,class C,class S> CUTLASS_DEVICE void before_softmax(A& acc,C const& coords,S const& shape){
    for(int i=0;i<cute::size(acc);i++){
      auto c=coords(i);int row=cute::get<0>(c),key=cute::get<1>(c);
      if(row>=recipe_m||key>=recipe_n||(recipe_causal&&key>row+recipe_n-recipe_m))acc(i)=-INFINITY;
      else acc(i)*=recipe_sq[row]*recipe_sk[key];
    }
  }
};
__global__ void v_global_quant(const __half* input,__nv_fp8_e4m3* transposed,float* scale,int n,int d){
  __shared__ float work[256];int tid=threadIdx.x;float mx=0;
  for(int i=tid;i<n*d;i+=256)mx=fmaxf(mx,fabsf(__half2float(input[i])));work[tid]=mx;__syncthreads();
  for(int r=128;r;r>>=1){if(tid<r)work[tid]=fmaxf(work[tid],work[tid+r]);__syncthreads();}
  float s=fmaxf(work[0]/448.f,1e-12f);if(!tid)*scale=s;
  for(int i=tid;i<n*d;i+=256)transposed[(i%d)*n+i/d]=__nv_fp8_e4m3(__half2float(input[i])/s);
}
__global__ void output_dequant(const cutlass::half_t* source,float* output,const float* scale,int count){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)output[i]=float(source[i])*scale[0];}
extern "C" int fp8_recipe_native(const void* q8,const void* k8,const void* v,const float* qs,const float* ks,float* out,int B,int H,int Hk,int M,int N,int D,int causal,void* stream){
  if(B<0||H<1||Hk<1||H%Hk||M<0||N<0||D!=128)return int(cudaErrorInvalidValue);if(!B||!M)return 0;if(!out)return int(cudaErrorInvalidValue);
  if(!N)return int(cudaMemsetAsync(out,0,size_t(B)*H*M*D*4,(cudaStream_t)stream));
  if(!q8||!k8||!v||!qs||!ks)return int(cudaErrorInvalidValue);cudaDeviceProp prop{};cudaGetDeviceProperties(&prop,0);if(prop.major!=9)return int(cudaErrorNotSupported);
#if defined(CUTLASS_ARCH_MMA_SM90_SUPPORTED)
  using Element=cutlass::float_e4m3_t;
  using Builder=cutlass::fmha::kernel::FmhaBuilder<Element,float,float,Shape<_128,_128,_128>,cute::tuple<int,_1,cute::tuple<int,int>>,cute::tuple<int,_1,cute::tuple<int,int>>,cute::tuple<_1,int,cute::tuple<int,int>>,RowScaleFusion,cutlass::gemm::KernelTmaWarpSpecializedCooperative,Option<Tag::kIsPersistent,true_type>,Option<Tag::kLoadsQSeparately,true_type>>;
  using Main=typename Builder::CollectiveMainloop;
  using Epi=cutlass::fmha::collective::FmhaFwdEpilogue<cutlass::half_t,float,typename Main::TileShapePV>;
  using Kernel=cutlass::fmha::kernel::FmhaKernelTmaWarpSpecialized<Main,Epi,typename Builder::TileScheduler,Option<Tag::kIsPersistent,true_type>,Option<Tag::kLoadsQSeparately,true_type>>;
  using Op=cutlass::device::Universal<Kernel>;cudaStream_t st=(cudaStream_t)stream;
  cutlass::DeviceAllocation<Element> vt(size_t(N)*D);cutlass::DeviceAllocation<cutlass::half_t> oh(size_t(M)*D);cutlass::DeviceAllocation<float> sv(1),lse(M);
  cutlass::KernelHardwareInfo hw;hw.device_id=0;hw.sm_count=prop.multiProcessorCount;
  for(int batch=0;batch<B;batch++)for(int head=0;head<H;head++){
    int64_t qhead=int64_t(batch)*H+head,khead=int64_t(batch)*Hk+head/(H/Hk);
    const float* qscale=qs+qhead*M;const float* kscale=ks+khead*N;
    cudaMemcpyToSymbolAsync(recipe_sq,&qscale,sizeof(qscale),0,cudaMemcpyHostToDevice,st);cudaMemcpyToSymbolAsync(recipe_sk,&kscale,sizeof(kscale),0,cudaMemcpyHostToDevice,st);
    cudaMemcpyToSymbolAsync(recipe_m,&M,sizeof(int),0,cudaMemcpyHostToDevice,st);cudaMemcpyToSymbolAsync(recipe_n,&N,sizeof(int),0,cudaMemcpyHostToDevice,st);cudaMemcpyToSymbolAsync(recipe_causal,&causal,sizeof(int),0,cudaMemcpyHostToDevice,st);
    v_global_quant<<<1,256,0,st>>>((const __half*)v+khead*N*D,(__nv_fp8_e4m3*)vt.get(),sv.get(),N,D);
    typename Op::Arguments args{make_tuple(1,1,M,N,D),{(const Element*)q8+qhead*M*D,make_stride(D,_1{},make_stride(M*D,M*D)),(const Element*)k8+khead*N*D,make_stride(D,_1{},make_stride(N*D,N*D)),vt.get(),make_stride(_1{},N,make_stride(N*D,N*D))},{oh.get(),make_stride(D,_1{},make_stride(M*D,M*D)),lse.get(),make_stride(_1{},make_stride(M,M))},hw};
    if(Op::can_implement(args)!=cutlass::Status::kSuccess)return int(cudaErrorNotSupported);cutlass::DeviceAllocation<uint8_t> workspace(Op::get_workspace_size(args));Op op;
    if(op.initialize(args,workspace.get(),st)!=cutlass::Status::kSuccess||op.run(st)!=cutlass::Status::kSuccess)return int(cudaErrorUnknown);
    output_dequant<<<(M*D+255)/256,256,0,st>>>(oh.get(),out+qhead*M*D,sv.get(),M*D);auto rc=cudaStreamSynchronize(st);if(rc!=cudaSuccess)return int(rc);
  }
  return int(cudaGetLastError());
#else
  return int(cudaErrorNotSupported);
#endif
}
