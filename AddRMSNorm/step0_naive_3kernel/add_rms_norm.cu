// ============================================================================
//  step0_naive_3kernel/add_rms_norm.cu
//
//  朴素实现：三个独立 kernel，各自一趟全量访存。
//  这不是"错的实现"，它是后面所有优化的**对拍基准**和**性能下限**。
//
//    h_t = h_{t-1} + x_t
//    y   = h_t * rsqrt(mean(h_t^2) + eps) * g
//
//  流量账（每 token，H = hidden，bf16 → 2H bytes）：
//    add    : 读 x(H) + 读 h(H) + 写 h(H)              = 3H
//    sumsq  : 读 h(H)                                  = 1H
//    norm   : 读 h(H) + 写 y(H)                        = 2H
//    合计                                              = 6H
//  外加 3 次 launch、2 次全量同步点、一个 [M] 的中间张量。
// ============================================================================
#include "../common/harness.cuh"

namespace {
using namespace hb;

// ---------------------------------------------------------------------------
// 1) add：h = h + x     （原地改写 residual，这是签名的一半）
// ---------------------------------------------------------------------------
__global__ void add_kernel(T* __restrict__ h, const T* __restrict__ x, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    h[i] = __float2bfloat16_rn(__bfloat162float(h[i]) + __bfloat162float(x[i]));
  }
}

// ---------------------------------------------------------------------------
// 2) sumsq：每行一个 block，算 Σx²，结果落到 ss[row]
// ---------------------------------------------------------------------------
__global__ void sumsq_kernel(const T* __restrict__ h, float* __restrict__ ss, int H) {
  __shared__ float smem[32];
  const size_t base = (size_t)blockIdx.x * H;
  float s = 0.f;
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    const float v = __bfloat162float(h[base + j]);
    s += v * v;
  }
  s = block_reduce_sum(s, smem, blockDim.x);
  if (threadIdx.x == 0) ss[blockIdx.x] = s;
}

// ---------------------------------------------------------------------------
// 3) normalize：y = h * rsqrt(ss/H + eps) * g
// ---------------------------------------------------------------------------
__global__ void norm_kernel(T* __restrict__ y, const T* __restrict__ h,
                            const T* __restrict__ w, const float* __restrict__ ss,
                            int H, float eps) {
  const size_t base = (size_t)blockIdx.x * H;
  const float inv   = rsqrtf(ss[blockIdx.x] / (float)H + eps);
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    const float hv = __bfloat162float(h[base + j]);
    const float wv = __bfloat162float(w[j]);
    y[base + j]    = __float2bfloat16_rn(hv * inv * wv);
  }
}

// ---------------------------------------------------------------------------
void launch_naive(const Buffers& b, const Shape& s, float eps, cudaStream_t st) {
  const long long n = (long long)s.M * s.H;
  constexpr int BLK = 256;

  add_kernel<<<(unsigned)((n + BLK - 1) / BLK), BLK, 0, st>>>(b.res, b.io, n);
  sumsq_kernel<<<s.M, BLK, 0, st>>>(b.res, b.scratch, s.H);
  norm_kernel<<<s.M, BLK, 0, st>>>(b.io, b.res, b.w, b.scratch, s.H, eps);
}

}  // namespace

int main(int argc, char** argv) {
  hb::Launcher L;
  L.name    = "step0_naive_3kernel";
  L.traffic = "add 3H + sumsq 1H + norm 2H = 6H, 3 launch";
  L.model_h = 6.0;
  L.variants.push_back({"naive", launch_naive});
  return hb::run_main(argc, argv, L);
}
