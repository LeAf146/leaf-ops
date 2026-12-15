# Attention vendor source provenance

The source directories below are copied from NVIDIA's `nvidia-cutlass==4.2.0.0` Python distribution, whose C++ source reports CUTLASS 4.2.0. The package was installed from PyPI's Aliyun mirror; the implementation itself remains NVIDIA's published distribution. This is a version pin, not a claim that a Git checkout at an unverified commit was inspected.

- `vendor/cutlass-examples/41_fused_multi_head_attention`: SM80 Tensor Core FMHA implementation.
- `vendor/cutlass-examples/88_hopper_fmha`: SM90 TMA/WGMMA, cooperative and ping-pong schedules, FP8 operands.
- `vendor/cutlass-examples/77_blackwell_fmha`: SM100 tcgen05/TMEM, correction warpgroup, persistent schedulers, native two-SM MLA kernel.

Original BSD-3-Clause copyright and license notices remain in the copied files. NVIDIA upstream project: https://github.com/NVIDIA/cutlass/tree/v4.2.0/examples . Individual stage runners are generated locally from the pinned runner scaffolding and instantiate fixed, real architecture collectives. They do not substitute a generic PyTorch fallback for these kernels.

Core CUTLASS and CuTe headers come from `$CUTLASS_PATH/include`; utility and common example dependencies come from `$CUTLASS_PATH/tools/util/include` and `$CUTLASS_PATH/examples/common`. The project environment installer pins that package, and the operator SHA256 manifest includes the copied source and generated runners. No new NVIDIA source version is fetched at build time.

Native two-SM coverage uses the published MLA attention shape: 128 query heads, 512 latent channels plus 64 rotary channels, a shared latent K/V cache. The project additionally supplies a real regular-MHA adapter: it packs C=[K,V,0] and Qlatent=[Q,0,0], then extracts the V columns of P*C. This preserves independent K/V attention for head dimensions up to256, but adds padding and packing; causal execution uses per-query valid lengths. Both the native runner and this adapter are SM100a cross-compiled and unexecuted on SM89. They must not be advertised as arbitrary-shape native FA4 throughput. The explicit split-K two-CTA CUDA comparison is a separate algorithm and is not native 2-SM MMA.
