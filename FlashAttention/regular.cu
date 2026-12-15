// Retain the pinned fixed runner as the actual native 2-SM collective source.
#define main native_mla_example_main
#include "runner.cu"
#undef main
#include "regular_pack.cu"
extern "C" int native_two_sm_regular(const void* q,const void* k,const void* v,void* out,int B,int H,int Hk,int M,int N,int D,int causal,void* stream){
    if(B<0||H<1||Hk<1||H%Hk||M<0||N<0||D<1||D>256||causal<0||causal>1)return int(cudaErrorInvalidValue);
    if(!B||!M)return 0;if(!q||!k||!v||!out)return int(cudaErrorInvalidValue);
    cudaDeviceProp props{};cudaGetDeviceProperties(&props,0);if(props.major!=10)return int(cudaErrorNotSupported);
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
    using R=Runner<Shape<_128,_128,Shape<_512,_64>>,IsPersistent<true>>;
    using Op=typename R::Operation;using Element=typename R::Element;cudaStream_t st=(cudaStream_t)stream;
    cutlass::DeviceAllocation<Element> pq(128*576),cache(size_t(std::max(N,1))*576);
    cutlass::DeviceAllocation<cutlass::half_t> po(128*512);cutlass::DeviceAllocation<float> lse(128);
    cutlass::KernelHardwareInfo hw;hw.device_id=0;hw.sm_count=props.multiProcessorCount;
    for(int batch=0;batch<B;batch++)for(int head=0;head<H;head++){
        auto qq=(const __half*)q+((int64_t)batch*H+head)*M*D;
        auto kk=(const __half*)k+((int64_t)batch*Hk+head/(H/Hk))*N*D;
        auto vv=(const __half*)v+((int64_t)batch*Hk+head/(H/Hk))*N*D;
        auto oo=(__half*)out+((int64_t)batch*H+head)*M*D;
        if(N)pack_mha_cache<<<(N*576+255)/256,256,0,st>>>(kk,vv,(__half*)cache.get(),N,D);
        int increment=causal?1:128;
        for(int first=0;first<M;first+=increment){
            int active=causal?std::max(0,std::min(N,first+N-M+1)):N;
            if(!active){cudaMemsetAsync(oo+first*D,0,size_t(std::min(increment,M-first))*D*2,st);continue;}
            pack_mha_q<<<(128*576+255)/256,256,0,st>>>(qq,(__half*)pq.get(),M,D,first,causal);
            typename Op::Arguments args{};
            args.problem_shape=make_tuple(_128{},active,make_shape(_512{},_64{}),1);
            args.mainloop.softmax_scale=1.f/std::sqrt(float(D));
            args.mainloop.ptr_q_latent=pq.get();args.mainloop.ptr_q_rope=pq.get()+512;
            args.mainloop.stride_q_latent=make_stride(int64_t(576),_1{},int64_t(128*576));args.mainloop.stride_q_rope=args.mainloop.stride_q_latent;
            args.mainloop.ptr_c_latent=cache.get();args.mainloop.ptr_k_rope=cache.get()+512;
            args.mainloop.stride_c_latent=make_stride(int64_t(576),_1{},int64_t(active)*576);args.mainloop.stride_k_rope=args.mainloop.stride_c_latent;
            args.epilogue.ptr_o=po.get();args.epilogue.stride_o=make_stride(int64_t(512),_1{},int64_t(128*512));args.epilogue.ptr_lse=lse.get();args.epilogue.stride_lse=make_stride(_1{},128);
            args.hw_info=hw;args.split_kv=1;args.is_fused_reduction=false;
            if(Op::can_implement(args)!=cutlass::Status::kSuccess)return int(cudaErrorNotSupported);
            cutlass::DeviceAllocation<uint8_t> workspace(Op::get_workspace_size(args));Op operation;
            if(operation.run(args,workspace.get(),st)!=cutlass::Status::kSuccess)return int(cudaErrorUnknown);
            unpack_mha<<<(128*D+255)/256,256,0,st>>>((const __half*)po.get(),oo,M,D,first,causal);
        }
    }
    return int(cudaGetLastError());
#else
    return int(cudaErrorNotSupported);
#endif
}
