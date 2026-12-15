# FP8 GEMM vendor provenance

CUTLASS 4.2.0 examples were copied from installed `nvidia-cutlass==4.2.0.0` distribution, extracted through `$CUTLASS_PATH/examples`. The package source was pinned in the shared `/root/cuda_ops` environment, and no network download is needed at build time.

Used and preserved sources:
- `67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling`: WGMMA, TMA operands/scales, groupwise, cooperative/persistent pipeline.
- `72_blackwell_narrow_precision_gemm`: MXFP8 and NVFP4 native scale-factor MMA examples.
- `81_blackwell_gemm_blockwise`: blockwise/groupwise native tcgen05 block-scaled GEMM.
- CUTLASS collective headers copied in `reference/collectives` for source-checked TMA predicates, scale stages and UTCCP details.

All upstream NVIDIA copyright notices and BSD-3-Clause license terms remain in copied examples. Runner source is instantiated from the pinned examples rather than a runtime generic fallback. A generated specialization that only compiled is labeled compile-only. SM90/SM100 target correctness and performance commands are in `verify_arch.sh`.

Our step14 wrapper is additional project glue around the official NVFP4×BF16 GEMM runner API: it consumes the actual packed E2M1 values and block scales created by step07 and passes global scales into epilogue alpha. It cross-compiles for SM100a but requires target-device validation of the scale layout/reordering and result; compilation is not a correctness claim.
