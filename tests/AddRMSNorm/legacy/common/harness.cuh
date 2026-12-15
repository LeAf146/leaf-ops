// ============================================================================
//  common/harness.cuh  —  AddRMSNorm 逐步优化教程的公共测例框架
//
//  这个头文件里没有任何算子实现，只有"怎么量"：
//    · 确定性数据生成（纯函数，任意下标可重算 → 不需要 pristine 副本）
//    · fp64 参考实现（host 侧，当作 ground truth）
//    · bf16 ULP 级别的对拍
//    · 拷贝带宽标定（roofline 的分母必须是实测值，不能用标称值）
//    · 计时 + "等效流量"反推
//
//  为什么要有"等效流量"：
//    WSL2 上跑不了 ncu，拿不到 dram__bytes。所以用
//        等效流量(H 的倍数) = ms × BW_实测 / (M · H · 2B)
//    来反推这个 kernel 实际搬了多少个 H。搬 4H 的实现该读出 ≈4.0；
//    读出 6.x 说明它真的搬了 6H（或没打满带宽，两者可区分于 GB/s 列）。
// ============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

namespace hb {

using T = __nv_bfloat16;

// ---------------------------------------------------------------------------
// 全局可调项（由命令行解析写入，各 step 的实现读它来分派变体）
// ---------------------------------------------------------------------------
inline int g_variant = -1; // -1 = 跑全部变体
inline int g_max_block = 0; // 0 = 用实现自己的默认策略
inline int g_batch_invariant = 0; // 1 = 锁死 block size（可复现）
inline int g_rows = 64; // 对拍的行数

// ---------------------------------------------------------------------------
// 基本类型
// ---------------------------------------------------------------------------
struct Shape {
    int M;
    int H;
};

struct Buffers {
    T* io = nullptr; // [M,H]  x 进 / y 出（原地改写，这是 vLLM 的签名）
    T* res = nullptr; // [M,H]  h_{t-1} 进 / h_t 出（原地改写）
    const T* w = nullptr; // [H]    gain
    float* scratch = nullptr; // 中间 buffer，>= M 个 float，给 step0/1 放 Σx²

    // 只有 step6 用得到
    __nv_fp8_e4m3* out8 = nullptr; // [M,H] 量化后的 y
    float* scales = nullptr; // [H/128][sld]
    int sld = 0;
};

struct Variant {
    const char* tag;
    void (*fn)(const Buffers&, const Shape&, float, cudaStream_t);
};

// step6 需要额外对拍 fp8 输出
using ExtraCheck = void (*)(const Buffers&, const Shape&, const T* y_ref, const T* h_ref, int rows);

struct Launcher {
    const char* name = "";
    const char* traffic = ""; // 人读的流量说明
    double model_h = 4.0; // 模型预期的"每 token 搬多少个 H"
    std::vector<Variant> variants;
    ExtraCheck extra = nullptr;
    bool needs_quant = false;
};

// ---------------------------------------------------------------------------
// 错误检查
// ---------------------------------------------------------------------------
#define HB_CUDA(call)                                                                              \
    do {                                                                                           \
        cudaError_t e_ = (call);                                                                   \
        if (e_ != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d  %s  -> %s\n", __FILE__, __LINE__, #call,     \
                cudaGetErrorString(e_));                                                           \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

// ---------------------------------------------------------------------------
// device 小工具
// ---------------------------------------------------------------------------
__inline__ __device__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// 需要调用者提供 >= 32 个 float 的 smem；返回时结果广播给所有线程
__inline__ __device__ float block_reduce_sum(float v, float* smem, int nthreads) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nw = (nthreads + 31) >> 5;
    v = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.f;
    if (wid == 0) v = warp_reduce_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

// 128-bit 打包（8 × bf16）
struct alignas(16) Pack8 {
    T v[8];
};
static_assert(sizeof(Pack8) == 16, "Pack8 must be 128-bit");

__inline__ __device__ Pack8 load_pack8(const T* __restrict__ p) {
    return *reinterpret_cast<const Pack8*>(p);
}
__inline__ __device__ void store_pack8(T* __restrict__ p, const Pack8& x) {
    *reinterpret_cast<Pack8*>(p) = x;
}

// ---------------------------------------------------------------------------
// 确定性数据生成：值只取决于 (seed, idx)，因此可以只重算前若干行，不必留副本
// ---------------------------------------------------------------------------
__host__ __device__ inline float hash_uniform(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x = x ^ (x >> 31);
    return (float)((x >> 40) * (1.0 / 16777216.0)); // [0,1)
}

// 近似正态（三角分布），并在 ~1/512 的位置放大成离群值 —— 离群值是 step6
// 量化精度的真实来源，不注入就测不出 per-1×128-block scale 的意义
__host__ __device__ inline T gen_value(uint64_t seed, size_t idx) {
    const float a = hash_uniform(seed ^ ((uint64_t)(idx * 2 + 1) * 0x9e3779b1ull));
    const float b = hash_uniform(seed ^ ((uint64_t)(idx * 2 + 2) * 0x85ebca6bull));
    float v = (a + b - 1.0f) * 1.2f; // 范围 ±1.2
    const float o = hash_uniform(seed ^ ((uint64_t)(idx * 7 + 13) * 0xc2b2ae35ull));
    if (o < (1.0f / 512.0f)) v *= 10.0f; // 离群值 ×10
    return __float2bfloat16_rn(v);
}

inline void fill_pure(T* p, size_t n, uint64_t seed, size_t base = 0) {
    for (size_t i = 0; i < n; ++i) p[i] = gen_value(seed, base + i);
}

// device 侧填充：值只取决于 (seed, base+idx)，所以可以只重算前若干行而不留副本
__global__ void fill_kernel(T* __restrict__ p, size_t n, uint64_t seed, size_t base) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) p[i] = gen_value(seed, base + i);
}

inline void fill_dev(T* d, size_t n, uint64_t seed, size_t base = 0) {
    if (n == 0) return;
    const int grid = (int)std::min<size_t>((n + 255) / 256, 65535);
    fill_kernel<<<grid, 256>>>(d, n, seed, base);
}

// ---------------------------------------------------------------------------
// fp64 参考实现（host 侧）
//   注意一个语义细节：第二趟用的 h 是**已经舍入成 bf16 之后**再读回来的值，
//   而不是 fp32 中间值。逐步实现必须统一这一点，否则 y 会有 1 ULP 的系统性漂移
//   （见 step4 的分析：寄存器常驻最容易在这里走偏）。
// ---------------------------------------------------------------------------
inline void reference(
    const T* x, const T* h0, const T* w, int rows, int H, float eps, T* y_ref, T* h_ref) {
    std::vector<double> t((size_t)H);
    for (int r = 0; r < rows; ++r) {
        const size_t base = (size_t)r * H;
        double ss = 0.0;
        for (int j = 0; j < H; ++j) {
            const double v
                = (double)__bfloat162float(x[base + j]) + (double)__bfloat162float(h0[base + j]);
            t[(size_t)j] = v; // bf16 + bf16 在 fp32 里是精确的
            ss += v * v;
            h_ref[base + j] = __float2bfloat16_rn((float)v);
        }
        const double inv = 1.0 / std::sqrt(ss / (double)H + (double)eps);
        for (int j = 0; j < H; ++j) {
            const double hv = (double)__bfloat162float(h_ref[base + j]); // 舍入后的 h
            const double wv = w ? (double)__bfloat162float(w[j]) : 1.0;
            y_ref[base + j] = __float2bfloat16_rn((float)(hv * inv * wv));
        }
    }
}

// ---------------------------------------------------------------------------
// 对拍
// ---------------------------------------------------------------------------
struct Diff {
    long n = 0;
    long n_nan = 0;
    int max_ulp = 0;
    long n_gt1ulp = 0;
    long n_gt2ulp = 0;
    double max_rel = 0.0;
    double max_abs = 0.0;
    bool ok(double rel_tol) const { return n_nan == 0 && n_gt2ulp == 0 && max_rel <= rel_tol; }
};

inline int ulp_bf16(T a, T b) {
    uint16_t ua, ub;
    std::memcpy(&ua, &a, 2);
    std::memcpy(&ub, &b, 2);
    const int ia = (ua & 0x8000u) ? -(int)(ua & 0x7fffu) : (int)(ua & 0x7fffu);
    const int ib = (ub & 0x8000u) ? -(int)(ub & 0x7fffu) : (int)(ub & 0x7fffu);
    return std::abs(ia - ib);
}

inline Diff compare(const T* got, const T* want, size_t n) {
    Diff d;
    d.n = (long)n;
    for (size_t i = 0; i < n; ++i) {
        const float a = __bfloat162float(got[i]);
        const float b = __bfloat162float(want[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++d.n_nan;
            continue;
        }
        const double ad = std::fabs((double)a - (double)b);
        const double rd = ad / (std::fabs((double)b) + 1e-30);
        if (ad > d.max_abs) d.max_abs = ad;
        if (rd > d.max_rel) d.max_rel = rd;
        const int u = ulp_bf16(got[i], want[i]);
        if (u > d.max_ulp) d.max_ulp = u;
        if (u > 1) ++d.n_gt1ulp;
        if (u > 2) ++d.n_gt2ulp;
    }
    return d;
}

// ---------------------------------------------------------------------------
// 带宽标定：拷贝 512 MB，取多次最小值。这就是本机的 roofline 分母。
// ---------------------------------------------------------------------------
__global__ void copy_kernel(const uint4* __restrict__ a, uint4* __restrict__ b, size_t n4) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) b[i] = a[i];
}

inline double calibrate_bw_gbps() {
    static double cached = -1.0;
    if (cached > 0) return cached;
    const size_t bytes = 512ull << 20;
    const size_t n4 = bytes / sizeof(uint4);
    uint4 *a = nullptr, *b = nullptr;
    HB_CUDA(cudaMalloc(&a, bytes));
    HB_CUDA(cudaMalloc(&b, bytes));
    HB_CUDA(cudaMemset(a, 1, bytes));
    cudaEvent_t e0, e1;
    HB_CUDA(cudaEventCreate(&e0));
    HB_CUDA(cudaEventCreate(&e1));
    double best = 1e30;
    for (int it = 0; it < 6; ++it) {
        HB_CUDA(cudaEventRecord(e0));
        copy_kernel<<<2048, 256>>>((const uint4*)a, b, n4);
        HB_CUDA(cudaEventRecord(e1));
        HB_CUDA(cudaEventSynchronize(e1));
        float ms = 0.f;
        HB_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        best = std::min(best, (double)ms);
    }
    HB_CUDA(cudaEventDestroy(e0));
    HB_CUDA(cudaEventDestroy(e1));
    HB_CUDA(cudaFree(a));
    HB_CUDA(cudaFree(b));
    cached = 2.0 * (double)bytes / (best * 1e6); // 读 + 写
    return cached;
}

// ---------------------------------------------------------------------------
// 计时
// ---------------------------------------------------------------------------
struct Timing {
    double ms = 0;
    int iters = 0;
};

template <class F> inline Timing time_it(F&& f, int warmup, double target_ms) {
    for (int i = 0; i < warmup; ++i) f();
    HB_CUDA(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    HB_CUDA(cudaEventCreate(&e0));
    HB_CUDA(cudaEventCreate(&e1));

    // 先测一次，按目标时长估迭代数
    HB_CUDA(cudaEventRecord(e0));
    f();
    HB_CUDA(cudaEventRecord(e1));
    HB_CUDA(cudaEventSynchronize(e1));
    float t1 = 0.f;
    HB_CUDA(cudaEventElapsedTime(&t1, e0, e1));
    int iters = (t1 > 0.f) ? (int)(target_ms / t1) : 200;
    iters = std::max(3, std::min(iters, 500));

    // 批量计时：把 iters 次放到同一个事件区间里，事件开销被摊薄。
    // 小 M 时单次 kernel 只有几微秒，逐次计时会被 cudaEvent 的 ~2-5us 开销淹没。
    HB_CUDA(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) f();
    HB_CUDA(cudaEventRecord(e1));
    HB_CUDA(cudaEventSynchronize(e1));
    float total = 0.f;
    HB_CUDA(cudaEventElapsedTime(&total, e0, e1));

    Timing tm;
    tm.ms = (double)total / iters;
    tm.iters = iters;
    HB_CUDA(cudaEventDestroy(e0));
    HB_CUDA(cudaEventDestroy(e1));
    return tm;
}

// ---------------------------------------------------------------------------
// 命令行解析
// ---------------------------------------------------------------------------
inline std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> out;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        if (q > p) out.push_back(std::atoi(s.substr(p, q - p).c_str()));
        p = q + 1;
    }
    return out;
}

} // namespace hb

// ---------------------------------------------------------------------------
// 主循环（每个 step 的 .cu 只 provide kernel + launch，然后调这个）
// ---------------------------------------------------------------------------
namespace hb {

inline int run_main(int argc, char** argv, const Launcher& L) {
    std::vector<int> Ms, Hs;
    int target_iter_ms = 60;
    float eps = 1e-6f;
    bool csv = false;
    bool quick = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "参数 %s 缺少取值\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--M") Ms = parse_int_list(next("--M"));
        else if (a == "--H") Hs = parse_int_list(next("--H"));
        else if (a == "--variant") g_variant = std::atoi(next("--variant").c_str());
        else if (a == "--eps") eps = (float)std::atof(next("--eps").c_str());
        else if (a == "--rows") g_rows = std::atoi(next("--rows").c_str());
        else if (a == "--max-block") g_max_block = std::atoi(next("--max-block").c_str());
        else if (a == "--batch-invariant") g_batch_invariant = 1;
        else if (a == "--iter-ms") target_iter_ms = std::atoi(next("--iter-ms").c_str());
        else if (a == "--csv") {
            csv = true;
        } else if (a == "--quick") quick = true;
        else if (a == "-h" || a == "--help") {
            std::printf("用法: %s [--M 1,32,1024] [--H 2048,4096,7168] [--variant N]\n"
                        "         [--eps 1e-6] [--rows 64] [--max-block N]\n"
                        "         [--batch-invariant] [--iter-ms 60] [--csv] [--quick]\n",
                argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "未知参数: %s（--help 看用法）\n", a.c_str());
            return 2;
        }
    }
    if (Ms.empty()) Ms = { 1, 32, 1024, 4096, 8192, 65536 };
    if (Hs.empty()) Hs = { 4096 };
    if (quick) {
        Ms = { 1024, 8192 };
        Hs = { 4096 };
    }

    // ---- 设备信息 ----
    cudaDeviceProp prop { };
    HB_CUDA(cudaGetDeviceProperties(&prop, 0));
    const double bw = calibrate_bw_gbps();

    std::printf("\n");
    std::printf("=====================================================================\n");
    std::printf(" %s   %s\n", L.name, L.traffic);
    std::printf("---------------------------------------------------------------------\n");
    std::printf(" 设备      : %s  (sm_%d%d, %d SM, L2 %.0f MB)\n", prop.name, prop.major,
        prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1048576.0);
    std::printf(" 实测带宽  : %.1f GB/s  (标称 %.1f GB/s, 达到 %.0f%%)\n", bw,
        2.0 * prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8.0) / 1e9,
        100.0 * bw / (2.0 * prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8.0) / 1e9));
    std::printf(" 模型流量  : %.2f H/token  (H = hidden, bf16 → 2H bytes/token)\n", L.model_h);
    std::printf("=====================================================================\n");
    std::printf("%8s %6s %-10s %10s %12s %8s  %s\n", "M", "H", "variant", "ms", "GB/s(model)",
        "eqH", "check");
    std::printf("---------------------------------------------------------------------\n");

    // 选要跑哪些变体
    std::vector<int> pick;
    if (g_variant < 0) {
        for (size_t i = 0; i < L.variants.size(); ++i) pick.push_back((int)i);
    } else {
        if (g_variant >= (int)L.variants.size()) {
            std::fprintf(stderr, "variant %d 不存在（共 %zu 个）\n", g_variant, L.variants.size());
            return 2;
        }
        pick.push_back(g_variant);
    }

    std::vector<std::string> csv_rows;
    for (int H : Hs) {
        for (int M : Ms) {
            if (M <= 0 || H <= 0) continue;

            // ---- 分配 ----
            Buffers b;
            const size_t n = (size_t)M * (size_t)H;
            const size_t nbytes = n * sizeof(T);
            const double need_gb = (2.0 * nbytes + (L.needs_quant ? nbytes * 0.5 : 0)) / (1 << 30);
            if (need_gb > 5.2) {
                std::printf("%8d %6d %-10s   -- 跳过（需要 %.2f GB 显存）\n", M, H, "-", need_gb);
                continue;
            }
            HB_CUDA(cudaMalloc((void**)&b.io, nbytes));
            HB_CUDA(cudaMalloc((void**)&b.res, nbytes));
            HB_CUDA(cudaMalloc((void**)&b.scratch, (size_t)M * sizeof(float)));

            // gain：host 生成后拷上卡
            T* w_dev = nullptr;
            HB_CUDA(cudaMalloc((void**)&w_dev, (size_t)H * sizeof(T)));
            {
                std::vector<T> wh((size_t)H);
                fill_pure(wh.data(), (size_t)H, 0x5EED5EEDull);
                HB_CUDA(
                    cudaMemcpy(w_dev, wh.data(), (size_t)H * sizeof(T), cudaMemcpyHostToDevice));
            }
            b.w = w_dev;

            if (L.needs_quant) {
                b.sld = ((M + 3) / 4) * 4;
                HB_CUDA(cudaMalloc((void**)&b.out8, nbytes / 2));
                if (H % 128 == 0)
                    HB_CUDA(
                        cudaMalloc((void**)&b.scales, (size_t)(H / 128) * b.sld * sizeof(float)));
            }

            fill_dev(b.io, n, 0x1234567ull);
            fill_dev(b.res, n, 0x89abcdefull);
            HB_CUDA(cudaDeviceSynchronize());

            // ---- 参考值 ----
            const int rows = std::min(g_rows, M);
            const size_t nref = (size_t)rows * H;
            std::vector<T> y_ref(nref), h_ref(nref);
            {
                std::vector<T> xh(nref), hh(nref), wh((size_t)H);
                HB_CUDA(cudaMemcpy(xh.data(), b.io, nref * sizeof(T), cudaMemcpyDeviceToHost));
                HB_CUDA(cudaMemcpy(hh.data(), b.res, nref * sizeof(T), cudaMemcpyDeviceToHost));
                HB_CUDA(
                    cudaMemcpy(wh.data(), w_dev, (size_t)H * sizeof(T), cudaMemcpyDeviceToHost));
                reference(
                    xh.data(), hh.data(), wh.data(), rows, H, eps, y_ref.data(), h_ref.data());
            }

            // ---- 每个变体 ----
            for (int vi : pick) {
                const Variant& V = L.variants[(size_t)vi];

                // 复位（只需前 rows 行，因为数据生成是纯函数）
                fill_dev(b.io, nref, 0x1234567ull);
                fill_dev(b.res, nref, 0x89abcdefull);
                HB_CUDA(cudaDeviceSynchronize());

                V.fn(b, Shape { M, H }, eps, 0);
                HB_CUDA(cudaDeviceSynchronize());

                std::vector<T> y_got(nref), h_got(nref);
                HB_CUDA(cudaMemcpy(y_got.data(), b.io, nref * sizeof(T), cudaMemcpyDeviceToHost));
                HB_CUDA(cudaMemcpy(h_got.data(), b.res, nref * sizeof(T), cudaMemcpyDeviceToHost));
                const Diff dy = compare(y_got.data(), y_ref.data(), nref);
                const Diff dh = compare(h_got.data(), h_ref.data(), nref);

                if (L.extra) L.extra(b, Shape { M, H }, y_ref.data(), h_ref.data(), rows);

                // ---- 计时 ----
                auto f = [&]() { V.fn(b, Shape { M, H }, eps, 0); };
                const Timing tm = time_it(f, 3, (double)target_iter_ms);

                const double bytes_h = (double)M * (double)H * 2.0;
                const double gbs_model = L.model_h * bytes_h / (tm.ms * 1e6);
                const double eqH = tm.ms * 1e-3 * bw * 1e9 / bytes_h;

                char okbuf[96];
                std::snprintf(okbuf, sizeof(okbuf), "y:%dulp%s h:%dulp%s", dy.max_ulp,
                    dy.ok(2e-2) ? "" : "!FAIL", dh.max_ulp, dh.ok(1e-6) ? "" : "!FAIL");

                std::printf("%8d %6d %-10s %10.4f %12.1f %8.2f  %s\n", M, H, V.tag, tm.ms,
                    gbs_model, eqH, okbuf);
                if (csv) {
                    char row[256];
                    std::snprintf(row, sizeof(row), "%s,%s,%d,%d,%s,%.5f,%.2f,%.2f,%d,%d,%d",
                        L.name, V.tag, M, H, L.traffic, tm.ms, gbs_model, eqH, dy.max_ulp,
                        dh.max_ulp, dy.ok(2e-2) && dh.ok(1e-6) ? 1 : 0);
                    csv_rows.push_back(row);
                }
                std::fflush(stdout);
            }

            HB_CUDA(cudaFree(b.io));
            HB_CUDA(cudaFree(b.res));
            HB_CUDA(cudaFree(b.scratch));
            HB_CUDA(cudaFree(w_dev));
            if (b.out8) HB_CUDA(cudaFree(b.out8));
            if (b.scales) HB_CUDA(cudaFree(b.scales));
        }
    }

    std::printf("---------------------------------------------------------------------\n");
    std::printf(" eqH = 等效流量(H 的倍数) = ms x %.1f GB/s / (M*H*2B)\n", bw);
    std::printf("       读出 6.0 => 真搬了 6H;读出 >模型值 => 没打满带宽\n");
    if (csv) {
        std::printf(" step,variant,M,H,traffic,ms,gbs,eqH,ulp_y,ulp_h,pass\n");
        for (auto& r : csv_rows) std::printf(" %s\n", r.c_str());
    }
    return 0;
}

} // namespace hb
