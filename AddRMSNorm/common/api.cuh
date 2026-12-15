#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <type_traits>

namespace rms {
using bf16 = __nv_bfloat16;
template <class T> __host__ __device__ inline float fp32(T x) { return static_cast<float>(x); }
template <class T> __host__ __device__ inline T narrow(float x) { return T(x); }
template <class T, int N> struct alignas(sizeof(T) * N) Pack {
    T v[N];
};
__device__ inline float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}
__device__ inline float warp_max(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
    return x;
}
__device__ inline float block_sum(float x, float* tmp) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = warp_sum(x);
    if (!lane) tmp[warp] = x;
    __syncthreads();
    float y = threadIdx.x < (blockDim.x + 31) / 32 ? tmp[threadIdx.x] : 0.f;
    if (!warp) y = warp_sum(y);
    if (!threadIdx.x) tmp[0] = y;
    __syncthreads();
    return tmp[0];
}
inline bool aligned(const void* p, int bytes) {
    return (reinterpret_cast<uintptr_t>(p) & (bytes - 1)) == 0;
}
inline int threads(int h, int vec, int rows, int policy) {
    const int limit = policy == 1 ? 1024 : policy > 32 ? policy : rows < 256 ? 1024 : 256;
    return std::max(32, std::min(limit, ((h + vec * 32 - 1) / (vec * 32)) * 32));
}
inline int validate(
    const void* x, const void* r, const void* w, int rows, int h, int xs, int rs, int ys) {
    if (rows < 0 || h <= 0 || xs < h || rs < h || ys != xs) return int(cudaErrorInvalidValue);
    if (rows == 0) return 0;
    if (!x || !r || !w) return int(cudaErrorInvalidValue);
    uintptr_t xb = reinterpret_cast<uintptr_t>(x), rb = reinterpret_cast<uintptr_t>(r),
              wb = reinterpret_cast<uintptr_t>(w);
    uintptr_t xe = xb + (size_t(rows - 1) * xs + h) * 2, re = rb + (size_t(rows - 1) * rs + h) * 2,
              we = wb + size_t(h) * 2;
    if ((xb < re && rb < xe) || (wb < xe && xb < we) || (wb < re && rb < we))
        return int(cudaErrorInvalidValue);
    return 0;
}
#define RMS_EXPORT(...)                                                                            \
    extern "C" int rms_run(void* x, void* r, const void* w, float* scratch, int rows, int h,       \
        int xs, int rs, int ys, float eps, int dtype, int variant, int policy, int gemma,          \
        void* stream) {                                                                            \
        int check = rms::validate(x, r, w, rows, h, xs, rs, ys);                                   \
        if (check || !rows) return check;                                                          \
        if (eps < 0.f || dtype < 0 || dtype > 1 || policy < 0 || policy > 1024                     \
            || (policy > 1 && policy % 32 != 0))                                                   \
            return int(cudaErrorInvalidValue);                                                     \
        cudaStream_t st = static_cast<cudaStream_t>(stream);                                       \
        if (dtype == 0) {                                                                          \
            using T = rms::bf16;                                                                   \
            __VA_ARGS__;                                                                           \
        } else {                                                                                   \
            using T = __half;                                                                      \
            __VA_ARGS__;                                                                           \
        }                                                                                          \
        return int(cudaGetLastError());                                                            \
    }
}
