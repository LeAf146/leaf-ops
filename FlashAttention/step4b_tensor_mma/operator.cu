#include <cuda_runtime.h>
#include <cutlass/half.h>
#include <cutlass/bfloat16.h>
#include "../vendor/cutlass-examples/41_fused_multi_head_attention/kernel_forward.h"
// A fixed SM80 Tensor Core FMHA specialization. Each launch addresses one
// physical batch and one query head, making GQA mapping explicit without copies.
template<class T> int launch(const void*q,const void*k,const void*v,void*out,float*acc,int B,int H,int Hk,int M,int N,int D,int causal,cudaStream_t st){
  using K=AttentionKernel<T,cutlass::arch::Sm80,false,32,64,256,false,false>;
  int bytes=sizeof(typename K::SharedStorage);auto kernel=attention_kernel_batched_impl<K>;
  auto rc=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(rc!=cudaSuccess)return int(rc);
  for(int b=0;b<B;b++)for(int h=0;h<H;h++){
    typename K::Params p{};p.query_ptr=(T*)q+((int64_t)b*H+h)*M*D;p.key_ptr=(T*)k+((int64_t)b*Hk+h/(H/Hk))*N*D;p.value_ptr=(T*)v+((int64_t)b*Hk+h/(H/Hk))*N*D;p.output_ptr=(T*)out+((int64_t)b*H+h)*M*D;p.output_accum_ptr=acc+((int64_t)b*H+h)*M*D;
    p.scale=1.f/sqrtf(float(D));p.head_dim=D;p.head_dim_value=D;p.num_queries=M;p.num_keys=N;p.num_keys_absolute=N;p.num_batches=1;p.num_heads=1;p.q_strideM=D;p.k_strideM=D;p.v_strideM=D;p.o_strideM=D;p.q_strideH=M*D;p.k_strideH=N*D;p.v_strideH=N*D;p.q_strideB=M*D;p.k_strideB=N*D;p.v_strideB=N*D;p.custom_mask_type=causal?K::CausalFromBottomRight:K::NoCustomMask;
    if(!K::check_supported(p))return int(cudaErrorNotSupported);kernel<<<p.getBlocksGrid(),p.getThreadsGrid(),bytes,st>>>(p);
  }
  return int(cudaGetLastError());
}
extern "C" int tensor_attention(int dtype,const void*q,const void*k,const void*v,void*out,float*acc,int B,int H,int Hk,int M,int N,int D,int causal,void*stream){
  if(dtype<1||dtype>2||B<0||H<1||Hk<1||H%Hk||M<0||N<0||D<1||D>256)return int(cudaErrorInvalidValue);
  if(causal&&M>N)return int(cudaErrorNotSupported);
  if(!B||!M)return 0;if(!q||!k||!v||!out||!acc)return int(cudaErrorInvalidValue);
  if(dtype==1)return launch<cutlass::half_t>(q,k,v,out,acc,B,H,Hk,M,N,D,causal,(cudaStream_t)stream);
  return launch<cutlass::bfloat16_t>(q,k,v,out,acc,B,H,Hk,M,N,D,causal,(cudaStream_t)stream);
}
