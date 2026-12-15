#define main native_nvfp4_example_main
#include "runner.cu"
#undef main
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
template<class L> __global__ void reorder_scale(const unsigned char* input,unsigned char* output,L layout,int rows,int kp){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<rows*(kp/16)){int row=i/(kp/16),group=i%(kp/16);output[layout(row,group*16,0)]=input[i];}}
#endif
// Values/scale buffers are produced by step07_nvfp4, no float/BF16 operand
// dequantization occurs. The two global scales are applied once in epilogue.
extern "C" int twolevel_nvfp4_gemm(const void* a,const void*b,const void*sfa,const void*sfb,const float* global_a,const float* global_b,void*out,int m,int n,int kp,void*stream){
    if(m<0||n<0||kp<0||m%128||n%128||kp%256)return int(cudaErrorInvalidValue);if(!m||!n)return 0;if(!a||!b||!sfa||!sfb||!global_a||!global_b||!out)return int(cudaErrorInvalidValue);
    cudaDeviceProp props{};cudaGetDeviceProperties(&props,0);if(props.major!=10)return int(cudaErrorNotSupported);
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
    cudaStream_t st=(cudaStream_t)stream;using Config=typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    auto shape=make_shape(m,n,kp,1);auto la=Config::tile_atom_to_shape_SFA(shape),lb=Config::tile_atom_to_shape_SFB(shape);
    cutlass::device_memory::allocation<typename ElementA::ScaleFactorType> sa(cosize(la)),sb(cosize(lb));
    cudaMemsetAsync(sa.get(),0,cosize(la),st);cudaMemsetAsync(sb.get(),0,cosize(lb),st);
    reorder_scale<<<(m*(kp/16)+255)/256,256,0,st>>>((const unsigned char*)sfa,(unsigned char*)sa.get(),la,m,kp);
    reorder_scale<<<(n*(kp/16)+255)/256,256,0,st>>>((const unsigned char*)sfb,(unsigned char*)sb.get(),lb,n,kp);
    float g0,g1;cudaMemcpyAsync(&g0,global_a,4,cudaMemcpyDeviceToHost,st);cudaMemcpyAsync(&g1,global_b,4,cudaMemcpyDeviceToHost,st);auto rc=cudaStreamSynchronize(st);if(rc!=cudaSuccess)return int(rc);
    auto da=cutlass::make_cute_packed_stride(StrideA{},make_shape(m,kp,1));auto db=cutlass::make_cute_packed_stride(StrideB{},make_shape(n,kp,1));auto dc=cutlass::make_cute_packed_stride(StrideD{},make_shape(m,n,1));
    typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,{m,n,kp,1},{(const typename ElementA::DataType*)a,da,(const typename ElementB::DataType*)b,db,sa.get(),la,sb.get(),lb},{{g0*g1,0.f},(const ElementC*)out,dc,(ElementD*)out,dc}};
    Gemm op;if(op.can_implement(args)!=cutlass::Status::kSuccess)return int(cudaErrorNotSupported);cutlass::device_memory::allocation<uint8_t> workspace(Gemm::get_workspace_size(args));
    if(op.initialize(args,workspace.get(),st)!=cutlass::Status::kSuccess||op.run(st)!=cutlass::Status::kSuccess)return int(cudaErrorUnknown);return int(cudaGetLastError());
#else
    return int(cudaErrorNotSupported);
#endif
}
