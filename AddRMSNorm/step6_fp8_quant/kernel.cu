#include "../common/api.cuh"
using namespace rms;
template <class T>
__global__ void norm_quant(T* x, T* r, const T* w, __nv_fp8_e4m3* out, float* scales, int rows,
    int h, int xs, int rs, int scale_ld, float eps, int gemma) {
    extern __shared__ unsigned char bytes[];
    T* values = reinterpret_cast<T*>(bytes);
    __shared__ float tmp[32];
    float ss = 0.f;
    int row = blockIdx.x;
    T* xr = x + size_t(row) * xs;
    T* rr = r + size_t(row) * rs;
    for (int j = threadIdx.x; j < h; j += blockDim.x) {
        T v = narrow<T>(fp32(xr[j]) + fp32(rr[j]));
        rr[j] = v;
        values[j] = v;
        ss = fmaf(fp32(v), fp32(v), ss);
    }
    float inv = rsqrtf(block_sum(ss, tmp) / h + eps);
    for (int j = threadIdx.x; j < h; j += blockDim.x) {
        T v = narrow<T>(fp32(values[j]) * inv * (fp32(w[j]) + gemma));
        values[j] = v;
        xr[j] = v;
    }
    __syncthreads();
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nwarps = blockDim.x / 32;
    for (int group = warp; group < (h + 127) / 128; group += nwarps) {
        float amax = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int j = group * 128 + lane + 32 * k;
            if (j < h) amax = fmaxf(amax, fabsf(fp32(values[j])));
        }
        amax = warp_max(amax);
        float scale = fmaxf(amax / 448.f, 1e-12f);
        if (!lane) scales[size_t(group) * scale_ld + row] = scale;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int j = group * 128 + lane + 32 * k;
            if (j < h) out[size_t(row) * h + j] = __nv_fp8_e4m3(fp32(values[j]) / scale);
        }
    }
}
extern "C" int rms_quant(void* x, void* r, const void* w, void* out, float* scales, int rows, int h,
    int xs, int rs, int scale_ld, float eps, int dtype, int gemma, void* stream) {
    int rc = validate(x, r, w, rows, h, xs, rs, xs);
    if (rc || !rows) return rc;
    if (!out || !scales || scale_ld < rows || scale_ld % 4 || h > 24000 || eps < 0 || dtype < 0
        || dtype > 1)
        return int(cudaErrorInvalidValue);
    if (dtype == 0)
        norm_quant<bf16><<<rows, 256, h * 2, static_cast<cudaStream_t>(stream)>>>((bf16*)x,
            (bf16*)r, (const bf16*)w, (__nv_fp8_e4m3*)out, scales, rows, h, xs, rs, scale_ld, eps,
            gemma);
    else
        norm_quant<__half><<<rows, 256, h * 2, static_cast<cudaStream_t>(stream)>>>((__half*)x,
            (__half*)r, (const __half*)w, (__nv_fp8_e4m3*)out, scales, rows, h, xs, rs, scale_ld,
            eps, gemma);
    return int(cudaGetLastError());
}
RMS_EXPORT(return int(cudaErrorNotSupported);)
