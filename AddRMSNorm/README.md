# AddRMSNorm：从朴素实现到最优实现

> 本文是"逐步优化"教程，不是 API 文档。每一步都给出：**为什么这一步值得做 → 改成什么样 → 预期收益 → 怎么验证 → 为什么还没到终点**。
> 最后一步是 2026-12 各主流库的实际形态（vLLM / FlashInfer / TensorRT-LLM），不是我自己编的"理想形态"。

---

## 0. 约定与性能模型

### 0.1 问题

```
h_t = h_{t-1} + x_t                          # [T, H] 残差，pre-norm 结构里必须保留
y   = h_t * rsqrt(mean(h_t^2) + eps) * g     # g 是 [H] 的 gain
```

**两个输出**：`h_t` 写回 residual 缓冲区，`y` 写到 output。签名天然是"双输入双输出原地改写"：

```cuda
// vLLM 的实际签名：input 既是 x 的输入，也是 y 的输出；residual 原地更新
void fused_add_rms_norm(Tensor& input, Tensor& residual, Tensor& weight, double eps);
```

> ⚠️ 第一个坑：如果你多分配一个 `h_t` 的临时 buffer，流量立刻从 4H 变 5H，融合收益归零。

### 0.2 硬件基线（用 roofline 记账，不跑之前先算）

| GPU | HBM 带宽（标称） | SM | BF16 稠密 |
|---|---|---|---|
| A100 SXM | 2.0 TB/s | 108 | 312 TFLOPS |
| H100 SXM | 3.35 TB/s | 132 | ~989 TFLOPS |
| B200 | ~8 TB/s | 148 | 2.25 PFLOPS |

H = 4096，bf16 → **每行 8 KB**。这个算子算术强度 ≈ 2 FLOP/Byte，永远是 **memory-bound**，所以本文所有讨论都归到一个问题：**平均每个 token 被迫搬多少 KB**。

| 每 token 流量 | H100 上 1M token 的理论耗时 | 备注 |
|---|---|---|
| 6H = 48 KB | 14.3 ms | 朴素三 kernel |
| 5H = 40 KB | 11.9 ms | 去掉一次多余的全行读 |
| 4H = 32 KB | **9.5 ms** | 融合单 kernel 的理论下限 |
| 3H = 24 KB | 7.2 ms | 只有"把 norm 推迟到下游 GEMM"才能达到 |

真实 kernel 通常跑到理论值的 85–90%（TLB、sector 浪费、尾部），所以 4H 的实测 ≈ 10.5–11 ms / 1M token。

### 0.3 launch 成本

单 kernel 启动 3–5 µs。prefill（T 大）时 9.5 ms 量级，launch 可忽略；**decode（T = batch × 1）时一个 kernel 只搬 32 KB × T，可能只有几 µs**，此时 launch 就是主要成本——后面 §6 的分叉就来源于此。

---

## 1. Step 0 — 朴素实现（三个 kernel，正确性基线）

```cuda
// 1) add：h = h + x
__global__ void add_kernel(T* h, const T* x, int64_t n) {
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) h[i] = (T)((float)h[i] + (float)x[i]);
}
// 2) sumsq：每行一个 block，算 Σx²
__global__ void sumsq_kernel(const T* h, float* ss, int H) {
  float s = 0.f;
  for (int j = threadIdx.x; j < H; j += blockDim.x) s += (float)h[j] * (float)h[j];
  ss[blockIdx.x] = block_reduce_sum(s);
}
// 3) normalize：y = h * rsqrt(ss/H + eps) * g
__global__ void norm_kernel(T* y, const T* h, const T* g, const float* ss, int H, float eps) {
  float inv = rsqrtf(ss[blockIdx.x] / H + eps);
  for (int j = threadIdx.x; j < H; j += blockDim.x)
    y[j] = (T)((float)h[j] * inv * (float)g[j]);
}
```

**流量**：3H（add）+ 1H（sumsq 读）+ 2H（norm 读+写）= **6H**，3 次 launch，2 个中间张量。

**为什么这是错的**：
1. sumsq 把 h 完整重读了一遍，而 add 刚刚写过它——数据还在 L2 里，白读；
2. 三次 launch 串行，中间有两次全量同步点；
3. `norm_kernel` 又要重读 h。

**这一步的价值**：它是后面所有优化的**对拍基准**。先把它跑对、把 fp32 参考和它逐位对齐，再谈优化。

---

## 2. Step 1 — 融合 add 与 sumsq（6H → 5H）

把"写 h"和"算 Σx²"合并到同一趟循环里，因为平方和只需要寄存器里的中间值：

```cuda
__global__ void add_sumsq_kernel(T* h, const T* x, float* ss, int H) {
  float s = 0.f;
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    float v = (float)h[j] + (float)x[j];
    h[j] = (T)v;
    s += v * v;                       // ← 关键：在寄存器里顺手累加，不重读
  }
  ss[blockIdx.x] = block_reduce_sum(s);
}
```

**收益**：6H → 5H（-17%），launch 3 → 2。

**验证**：ncu 看 `dram__bytes.sum`，应该正好是 5 × T × H × 2。

**为什么还不够**：还剩两次全量 pass，而第二次（normalize）读的 h 是第一次刚写过的——本来可以留在片上。

---

## 3. Step 2 — 单 kernel 两趟循环（5H → 4H，但只对 cache 友好时成立）

一行一个 CTA，第一趟算并写回 h，CTA 级规约，第二趟读 h 算 y：

```cuda
template <int VEC>  // VEC = 8 for bf16 → 128-bit
__global__ void fused_add_rms_norm_kernel(T* __restrict__ io,      // x in / y out
                                          T* __restrict__ res,     // h，原地
                                          const T* __restrict__ w,
                                          float eps, int H) {
  const int64_t row = blockIdx.x;
  T* x = io + row * H;
  T* h = res + row * H;
  __shared__ float s_inv;

  float ss = 0.f;
  for (int i = threadIdx.x; i < H / VEC; i += blockDim.x) {
    pack_t<T, VEC> vx = load128(x + i * VEC), vh = load128(h + i * VEC);
    pack_t<T, VEC> s;
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      float t = (float)vx[j] + (float)vh[j];
      s[j] = (T)t;
      ss += t * t;                       // fp32 累加
    }
    store128(h + i * VEC, s);            // 第一趟就写回
  }
  // CTA 规约（cub::BlockReduce 或自写 shfl + smem）
  using BR = cub::BlockReduce<float, 1024>;
  __shared__ typename BR::TempStorage tmp;
  ss = BR(tmp).Reduce(ss, CubAddOp{}, blockDim.x);
  if (threadIdx.x == 0) s_inv = rsqrtf(ss / H + eps);
  __syncthreads();

  for (int i = threadIdx.x; i < H / VEC; i += blockDim.x) {
    pack_t<T, VEC> vh = load128(h + i * VEC), vw = load128(w + i * VEC), o;
#pragma unroll
    for (int j = 0; j < VEC; ++j) o[j] = (T)((float)vh[j] * s_inv * (float)vw[j]);
    store128(x + i * VEC, o);
  }
}
```

**收益**：HBM 层面 4H（x 读、h 读、h 写、y 写），launch 1 次。

**但注意**：第二次读 `h` 只有在 **L1/L2 命中** 时才是"免费"的。一行 8 KB，CTA 刚写过、还在 L1 里的概率取决于 block 大小和 SM 上并发 CTA 数。T 很大时 L2 会被别的 CTA 冲掉，实测会退化成 5H。所以下一节才是真优化。

**验证**：对比 `dram__bytes.sum` 是 4H 还是 5H；对比 `l1tex__t_sectors` 的命中率。

---

## 4. Step 3 — 向量化与 block size 策略（把 4H 真正跑满带宽）

单看流量不变，这一步解决**能不能打满带宽**。

1. **128-bit 访问是硬要求**：bf16 用 8 元素 packed load/store。vLLM 的判据是 `hidden % 8 == 0 && 指针 16B 对齐 && stride 对齐`，否则落回标量路径（这正是很多"融合了反而更慢"的真实原因）。
2. **CUDA 标量路径也要留**：`H % 8 != 0` 的模型（如 11008）必须能跑，只是慢。
3. **block size 随 T 变**（vLLM 实测策略，见 `csrc/layernorm_kernels.cu`）：

   ```cpp
   const int max_block_size = batch_invariant ? 1024 : ((num_tokens < 256) ? 1024 : 256);
   dim3 block(std::min(H / VEC, max_block_size));
   ```
   T 小时用 1024 线程（一个 CTA 吃满一行，减少尾部浪费）；T 大时降到 256，让更多 CTA 同时在 SM 上做 memory-level parallelism。
4. **确定性陷阱**：block size 依赖 T，会让不同 batch 的规约顺序不同、结果不 bit-exact。vLLM 的 `batch_invariant` 模式把 block 锁死 1024 就是为此。做 RL / 复现实验必须注意。

**验证**：`dram__throughput.avg.pct_of_peak_sustained_elapsed` 应 > 80%；`smsp__inst_executed` 里标量路径的指令数应显著下降。

---

## 5. Step 4 — 让第二趟不再回 HBM（寄存器/共享常驻）

两种做法，按 H 大小选：

**A. 整行驻留寄存器**（H ≤ 线程数 × 单线程元素数，典型 H ≤ 4096、1024 线程 × 4 元素）：

```cuda
float v[4];                      // 4 个元素/线程，全程不重读
// 第一趟存下，规约后直接从 v 算 y
```
代价：寄存器压力上升，occupancy 下降。H = 7168 时 7 元素/线程就撑得住，H = 16384 就不行了。

**B. 整行驻留 shared**（H × 2B ≤ 48 KB，几乎覆盖所有 LLM 的 H ≤ 16384）：
第一趟写 shared，规约后从 shared 读。彻底不碰 HBM 第二次。

**C. 无同步的激进变体**（kernelbench 上见过的手法）：每个 warp **冗余地**把整行读一遍（靠 L1 broadcast），于是只需要 warp 内 `shfl` 规约、**不需要 `__syncthreads`**，一个 CTA 里多个 warp 各处理一行。条件是整行能放进 L1 且 broadcast 有效——H ≤ 2048 时很香，H = 4096 就开始亏。

**收益**：把"4H 但在大 T 下退化成 5H"钉死在 4H。

**验证**：构造 T = 64K 的压力测试，看 `dram__bytes` 是否仍等于 4H（退化的话会是 5H）。

---

## 6. Step 5 — 分叉：M 小和 M 大，最优形态不是同一个

这是 2026 年最值得知道的一点（TensorRT-LLM 把这个写进了注释和常量里）：

```
# Hidden-dim bounds of the warp-specialized fused_add_rms_norm_quant kernel
_WS_MIN_N = 2048
_WS_MAX_N = 16384
# Row-count crossover: below this the one-CTA-per-row reduce_fusion kernel
# (fused_add_rmsnorm_fp4_quantize) is faster; at/above it the
# warp-specialized kernel's DMA-ahead pipeline wins.
# Measured at N=7168 on GB200 (ws first overtakes at M=4096, ~6% faster;
# M<=3072 favors reduce_fusion)
_WS_M_THRESHOLD = 4096
```

| 场景 | 最优形态 | 理由 |
|---|---|---|
| M < ~4096（decode / 小 batch） | **一 CTA 一行**（就是我们 Step 2–4 的形态） | 并行度靠 M 撑，warp specialization 的启动成本收不回 |
| M ≥ 4096（长 prefill） | **warp-specialized + DMA-ahead 流水**：一个 warp 组只负责 TMA 搬运，另一组只做数学，用多级 buffer 让搬运和计算重叠 | CTA 内并行度足够，隐藏 HBM 延迟靠流水而不是 occupancy |

warp-specialized 版的骨架（`cp.async.bulk` / TMA + mbarrier）：

```cuda
if (warp_id == PRODUCER) {
  for (tile : tiles) { tma_load(x_tile, h_tile); mbarrier_arrive(); }
} else if (warp_id == CONSUMER) {
  for (tile : tiles) { mbarrier_wait(); add_and_accumulate(); tma_store(h_tile); }
}
```

**结论**：不存在"一个 kernel 打天下"。你的实现要么按 M 分派两个 kernel，要么把阈值做成可调参数并在目标形状上实测。

---

## 7. Step 6 — 不再单打独斗：把邻居吞进来（真正的天花板）

单算子已经贴着 4H 的下限，进一步收益只能来自"让别人消失"。

### 7.1 向下：融合 FP8 1×128 block 量化

FlashInfer 的 `fused_add_rmsnorm_fp8_block_quant` 就是这个形态：一次 pass 同时产出 **normed_out（bf16）**、**out（fp8）**、以及 **per-1×128-block 的 fp32 scale**，而且 scale 排成 **column-major、TMA 对齐**的布局给 `deep_gemm` 直接用。

```cuda
// 每 128 个元素一组：amax → scale = amax / 448 → 量化
float amax = warp_absmax(v[0..127]);
float scale = fmaxf(amax / 448.f, 1e-12f);
uint8_t q = cvt_e4m3(v * (1.f / scale));
```
收益：省掉"bf16 写 + 再读 + 量化"两次全量往返（3H）。

### 7.2 向上：融合 TP 的 all-reduce

`fuse_allreduce_rms`：all-reduce 和 norm 的规约共享同一个同步点，不用等 all-reduce 落地再起一次 kernel。vLLM 文档给的端到端增益是 **5–20%**（O2 级，Hopper/Blackwell + TP > 1，支持 FP16/BF16、FP8 静态、NVFP4）。

### 7.3 更远：把 norm 折进下游 GEMM

- **FlashNorm**（arXiv 2407.09577）：用数学等价变换把 RMSNorm 吸收进相邻线性层；论文里提到 CUTLASS-backed 的"RMS 累加在 mainloop、归一化推迟到 epilogue"的融合 kernel 正在做。
- **PyTorch 的 "Towards Free Normalization"**（2026-07）：把 normalization 融进 GEMM/attention kernel 的 mainloop，用 TLX 写 warp-specialized GEMM。它的硬限制写得很直白：融合要求一个 CTA 覆盖整个 N（被单 CTA 上限 ~512 × cluster 8 = 4096 卡住），所以只适用于 N ≤ 4096 的层。

**这就是 3H 的来源**：只要 norm 不单独产生写回，流量就少一截。

---

## 8. 收尾：验证清单

正确性：
- [ ] 与"Step 0 朴素版 + fp32 累加"逐位对拍（注意 eps 位置、Gemma 的 `(1+g)` 变体）
- [ ] `H % 8 != 0`、非连续 stride、`T = 0` 的边界
- [ ] `input` 与 `residual` 指针相同（原地极限情况）时的行为

性能：
- [ ] `dram__bytes.sum == 4H`（不是 5H、不是 6H）
- [ ] `dram__throughput.avg.pct_of_peak_sustained_elapsed > 80%`
- [ ] 在 M ∈ {1, 32, 1024, 8192, 65536} × H ∈ {2048, 4096, 7168} 上扫一遍，确认 M 分叉阈值
- [ ] 确定性：同一 token 在不同 batch 里输出是否 bit-exact（要就锁 block size）

常见错误：
1. 多分配一个 `h_t` buffer → 流量回到 5H；
2. 忘了写回 residual → 下一层用错数据（而且是静默的）；
3. 用 fp16 累加 Σx² → H 大时精度崩；
4. 向量化条件只查了 `hidden % 8` 没查指针对齐 → misaligned fault；
5. block size 随 T 变但声称 batch-invariant。

---

## 参考

- vLLM `csrc/layernorm_kernels.cu`（`fused_add_rms_norm_kernel` 的完整实现与 block size 策略）：https://raw.githubusercontent.com/vllm-project/vllm/main/csrc/layernorm_kernels.cu
- vLLM 融合 pass 文档（`fuse_allreduce_rms` 5–20%、`fuse_norm_quant`）：https://docs.vllm.tw/en/latest/design/fusions/
- FlashInfer norm API（`fused_add_rmsnorm_quant` / `fused_add_rmsnorm_fp8_block_quant`）：https://docs.flashinfer.ai/api/norm.html
- FlashInfer `norm/__init__.py`（1×128 block scale 的 TMA 对齐布局说明）：https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/norm/__init__.py
- TensorRT-LLM `rms_norm.py`（warp-specialized 阈值 `_WS_M_THRESHOLD = 4096`）：https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/modules/rms_norm.py
- TensorRT-LLM `rms_norm_fuse_residual.py`（CUDA Tile 版双趟实现）：https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/93cb6518b6d6dbd6095748189e626db731f44545/tensorrt_llm/_torch/cuda_tile_kernels/rms_norm_fuse_residual.py
- PyTorch, "Towards Free Normalization: Fusing Normalization into GEMM and Attention Kernels"：https://pytorch.org/blog/towards-free-normalization-fusing-normalization-into-gemm-and-attention-kernels/
- FlashNorm（arXiv 2407.09577）：https://arxiv.org/abs/2407.09577
- vLLM allreduce+rms fusion 源码说明：https://docs.vllm.ai/en/v0.16.0/api/vllm/compilation/passes/fusion/allreduce_rms_fusion/
