# w8a8_block_fp8_matmul：从朴素实现到最优实现

> 逐步优化教程。这是五个算子里唯一 **compute-bound** 的，也是唯一"精度决定实现形态"的。
> 全文围绕一个问题：**细粒度的 scale 怎么和 tensor core 的 K 分块对上**。

---

## 0. 问题与两种 regime

```
C[M,N] = A[M,K] @ B[K,N]
A: 激活，w8a8 里量化到 FP8-E4M3，动态 per-token（或 per-1×128）
B: 权重，量化到 FP8-E4M3，per-channel 或 per-128×128 block（离线标定）
累加：fp32；输出：反量化回 bf16/fp16（或直接给下一个 fp8 算子）
```

**先分清两种 regime，它们的最优解完全不同**：

| | prefill（M 大，如 4096） | decode（M 小，如 8） |
|---|---|---|
| 算术强度 | 2MNK / (MK+KN+MN) ≈ O(M) | ≈ 2K/(K+N) ≈ **2 FLOP/Byte** |
| 瓶颈 | **tensor core 利用率** | **权重从 HBM 流过的带宽** |
| W8A8 的收益 | 2× 算力（fp8 MMA 是 bf16 的 2×） | **权重流量减半 → 近 2×** |
| 优化重点 | 反量化开销、流水、occupancy | 别浪费一个字节，别多一次读 |

这张表解释了一件反直觉的事：**decode 阶段 W8A8 的收益比 prefill 更"诚实"**——它不需要你把 tensor core 打满，只需要把权重少搬一半。

**基线数据**：DeepGEMM 在 H800 上报的是 **1550 TFLOPS**（fp8）；H100 SXM 的 fp8 稠密峰值约 1979 TFLOPS，B200 约 4.5 PFLOPS（均为厂商标称，用于 roofline 粗算）。

---

## 1. Step 0 — 朴素实现：反量化到 bf16 再用 cuBLAS

```python
a_bf16 = (a_fp8.float() * a_scale).to(torch.bfloat16)   # 一整个 kernel，读 MK 写 2MK
b_bf16 = (b_fp8.float() * b_scale).to(torch.bfloat16)
c = torch.matmul(a_bf16, b_bf16)                        # cuBLAS bf16
```

**为什么错**（三个层次）：

1. 多出 `MK + 2MK` 和 `KN + 2KN` 的 HBM 流量，而且这一步是**纯搬运**；
2. 回到了 bf16 tensor core，只有 fp8 一半的算力；
3. 中间张量 `a_bf16`/`b_bf16` 占用显存（decode 时权重常驻，白占一倍）。

**收益为负**：只有在"硬件没有 fp8 MMA"（如 A100）时才是唯一选择。

**这一步的价值**：作为精度参考（fp8 路线的误差上限就是它），以及没有 fp8 硬件时的 fallback。

---

## 2. Step 1 — 直接用 FP8 tensor core + per-tensor scale

FP8 MMA 的语义是 `D = A·B + C` 全程 fp8 输入、fp32 累加。反量化放到 epilogue：

```cuda
// 一次 MMA 打完整个 K，最后乘一个标量
c_bf16[i] = (T)((float)c_fp32[i] * (scale_a * scale_b));
```

**为什么可以"最后乘一次"**：per-tensor scale 与 M/N/K 都无关，是一个常数，可以提到求和外面：

```
Σ_k (a_k·sa)·(b_k·sb) = sa·sb · Σ_k a_k·b_k
```

**收益**：拿到 2× 算力，零反量化开销。

**为什么不够**：精度。E4M3 只有 ~±448 的范围和 3 位尾数，激活里的离群值会把整个张量压进 denormal。**实测中 per-tensor 的 W8A8 在多数模型上掉点明显**，所以现实里几乎不用。

---

## 3. Step 2 — per-token A + per-channel B（**关键洞察：仍然可以 epilogue 乘**）

```
sa: [M]     每行一个（运行时动态算 amax）
sb: [N]     每列一个（离线标定）
```

此时求和不再是全局常数，但**仍然与 k 无关**：

```
C[m,n] = sa[m] · sb[n] · Σ_k a[m,k]·b[k,n]
```

所以：

```cuda
// epilogue：把两个向量外积成 [M, N] 的 scale，逐元素乘
c[m][n] = c_fp32[m][n] * sa[m] * sb[n];
```

**这一步是整个文档最重要的分水岭**：

> **scale 只在 M 或 N 方向变化时 → epilogue 一次乘完，几乎零成本。**
> **scale 在 K 方向也变化时 → 必须分段提升（Step 3），成本陡增。**

per-token + per-channel（也就是标准的 W8A8）落在前一种，所以它在工程上非常划算——这也是它成为 INT8/FP8 量化主流方案的原因。

**代价**：需要一次 amax 规约（读一遍 A）来算 `sa`。**这就是为什么 Step 6 要把量化融进上游 kernel**——否则你为了省一次反量化，又加了一次全量读。

---

## 4. Step 3 — K 维细粒度：1×128 激活 + 128×128 权重（DeepSeek-V3 配方）

Fine-grained 量化的动机：per-token 仍然假设"一行里所有 K 共用一 scale"，而离群值往往集中在**某些通道区间**上。DeepSeek-V3 的做法是：

```
sa: [M, K/128]        激活每 128 个 K 一个 scale
sb: [N/128, K/128]    权重每 128×128 的 block 一个 scale
```

于是求和**不能**再提取常数：每个 128-K 段的乘积要用不同的 scale。做法是**分段提升（promotion）**：

```cuda
float accum[WGMMA::kNumAccum];              // fp8 段的部分和
float final_accum[WGMMA::kNumAccum];        // fp32 最终累加器
memset(final_accum, 0, sizeof(final_accum));

for (int kb = 0; kb < BLOCK_K / WGMMA::K; ++kb) {
  WGMMA::wgmma(desc_a, desc_b, accum, kb);  // 只累加 fp8 乘积
}
warpgroup_commit_batch();
warpgroup_wait<0>();

// Promote with scales —— 这一段就是 DeepGEMM 的核心
float s00 = scale_a_0 * scale_b_0;
float s10 = scale_a_1 * scale_b_0;
float s01 = scale_a_0 * scale_b_1;          // 第二个 N block 用不同的 sb
float s11 = scale_a_1 * scale_b_1;
#pragma unroll
for (int i = 0; i < WGMMA::kNumAccum / 4; ++i) {
  bool pred = kMustUseUniformedScaleB || i < num_former_iters;
  final_accum[i*4 + 0] += (pred ? s00 : s01) * accum[i*4 + 0];
  final_accum[i*4 + 1] += (pred ? s00 : s01) * accum[i*4 + 1];
  final_accum[i*4 + 2] += (pred ? s10 : s11) * accum[i*4 + 2];
  final_accum[i*4 + 3] += (pred ? s10 : s11) * accum[i*4 + 3];
}
```

（这就是 `deep_gemm/include/deep_gemm/fp8_gemm.cuh` 里的真实循环，变量名都一样。）

**核心矛盾：promotion 走 CUDA Core，不是 Tensor Core。**

- promotion 是标量/向量 FFMA，吞吐比 tensor core 低一个数量级；
- 每做一条 wgmma 就 promotion 一次 → **CUDA Core 变成瓶颈，Tensor Core 等它**；
- 所以要在"精度要求"和"FFMA 次数"之间找平衡：**一个 `BLOCK_K`（通常 128）promotion 一次**，而 `BLOCK_K/WGMMA::K = 128/32 = 4` 条 wgmma 才提一次。

**历史细节（很值得知道）**：早期 DeepGEMM 手写了 promotion 与 MMA 的指令级交错（FFMA interleaving），还调了 SASS 的 `yield`/`reuse` 位；**2025 年 7 月之后 NVCC 12.9 能自动做这个交错，手写优化被删掉了**。编译器追上了手写 kernel 的关键技巧——这提醒你：先确认编译器能不能自动搞定，再决定要不要手写。

**scale 的布局也是性能问题**：scale 张量本身也要被 TMA 搬，所以必须
- 满足 TMA 的对齐要求；
- 转置成 **MN-major**；
- 按 `k_iter * kNumStages + stage` 的方式排，才能和流水线的 stage 索引对上。

（`sm90_fp8_gemm_1d2d.cuh` 里的 `ld_shared(smem_sfb + k_iter * kNumStages + s)` 就是这个布局。）

---

## 5. Step 4 — 流水：TMA + warp specialization + persistent

到 Step 3，单 CTA 的逻辑已经对了，但 GPU 大部分时间在等数据。

```cuda
// 典型的 Hopper fp8 GEMM CTA 结构
if (warp_group == PRODUCER) {
  for (k_iter) {
    tma_load(smem_a[stage], smem_b[stage], smem_sfa[stage], smem_sfb[stage]);
    mbarrier_arrive(bar_full[stage]);
  }
} else if (warp_group == MATH) {
  for (k_iter) {
    mbarrier_wait(bar_full[stage]);
    wgmma(...);                  // 4 条
    promote(scale_a[stage], scale_b[stage]);
    mbarrier_arrive(bar_empty[stage]);
  }
} else if (warp_group == EPILOGUE) {
  // 和下一个 CTA 的 mainloop 重叠
  store_c(...);
}
```

四个要点：

1. **TMA 搬 A/B/scale 四样东西**，全部异步、多 stage 环形 buffer（通常 4–8 stage）；
2. **scale 也要进 smem**，而且因为要 TMA 搬，必须是 MN-major + 对齐；
3. **epilogue 和 mainloop 重叠**：当前 CTA 在写 C 的时候，SM 不该闲着——用 persistent kernel（一个 CTA 处理多个输出 tile）或 2-stage epilogue 实现；
4. **persistent + tile 调度**：grid 固定为 SM 数 × k，靠循环取 tile；这样避免 CTA 启动/退出开销，也能做 swizzle 提高 L2 命中。

**收益**：从"能跑"到 60–80% 峰值。DeepGEMM 在 H800 上 1550 TFLOPS 就是这个层次。

---

## 6. Step 5 — Blackwell（SM100）：换指令集 + 硬件做 scale

| Hopper (SM90) | Blackwell (SM100) |
|---|---|
| `wgmma.mma_async`，累加器在**寄存器** | `tcgen05.mma`，累加器在 **TMEM**（256 KB/SM） |
| 操作数从 smem 读 | 支持 **2-CTA MMA**（一对 CTA 共享一个 MMA，各 stage 一半 B）+ **multicast** |
| 无原生 block scale | **原生 block-scaled MMA**：`tcgen05.mma.block_scale` |
| 转置靠 `ldmatrix`/手工 | **UTCCP** 片上转置单元 |

CUTLASS 对 `tcgen05` 的总结：7 条新 MMA 指令，**比 Hopper 的 WGMMA 快 2–4×**，其中 `tcgen05.mma.cta_group::[1|2].kind::f8f6f4` 是 **Hopper FP8 的 2×**，并且 `f4/f6/f8` 可以**带 scale factor 混精**。

**"原生 block scale" 意味着什么**：MXFP8（E4M3 值 + **每 32 个 K 元素一个 E8M0 scale**，OCP MX 规范）和 NVFP4（每 16 元素一个 E4M3 scale）由 MMA 硬件自己反量化，**软件完全不用写 promotion 循环**。这直接消掉了 Step 3 的全部复杂度。

代价：scale 的粒度和布局被硬件定死（32 / 16 元素一块，E8M0 是 2 的幂），你不能自定义。

**目前的工程现状**（2026-12）：
- **DeepGEMM** 已统一到 SM100/SM103，走 DeepJIT（运行期编译，安装时无需 nvcc）；2026-09 加了 Sparse Indexer / Mega Gate / Mega mHC；2026-11 加了 Mega MoE + **GEMM FP8 stochastic rounding & bias**。vLLM 内置的版本是 **2.8.1（26/09/30 release）**。
- FlashInfer 侧有 `cake_deepgemm` 把 DeepGEMM 系列 kernel 生成到 SM100a/SM103a，还在调 **2-CTA prologue、early TMA load、descriptor prefetch**。

---

## 7. Step 6 — 把量化搬到上游（否则省下来的又送回去）

W8A8 的隐含成本：**算 `sa` 要读一遍 A，量化要写一遍 A_fp8**。如果不融合，你为了省一次反量化，先付了 2 次全量读写。

融合点（每个都在别的文档里展开）：

| 上游 | 融合产物 | 省什么 |
|---|---|---|
| RMSNorm / AddRMSNorm | `fused_add_rmsnorm_fp8_block_quant` | 一次 bf16 写 + 读 |
| silu_and_mul | `fuse_act_quant` / `silu_and_mul_quant` | 一次 bf16 写 + 读 |
| attention | `fuse_attn_quant` | 同上 |

关键细节：**scale 的输出布局必须和目标 GEMM 期望的一致**。FlashInfer 的文档明确写了它输出的是"**column-major、TMA 对齐**"的 1×128 block scale，就是为了直接喂给 `deep_gemm`。

---

## 8. Step 7 — 精度修复的四种手段

W8A8 掉点时按顺序试：

1. **E8M0（2 的幂）scale**：MXFP8 规范如此；好处是不用做乘法（只改指数位），坏处是粒度粗（3 dB 一步）。工程上要注意 **E8M0 的 scale 必须 upcast 到 fp32 才能过 CUTLASS 的检查**——这是 vLLM 实际踩过的 bug，会导致整层 fallback。
2. **Hadamard / 随机正交旋转**：在量化前把 A 乘一个正交矩阵，把离群值摊平。代价是一次额外的 GEMM（或快速 Hadamard 变换），能融合进上游 kernel。
3. **两级 scale（NVFP4）**：block scale（E4M3）+ 一个 per-tensor 的 fp32 二级 scale，把 block scale 的动态范围也标准化。Blackwell 原生支持。
4. **Stochastic rounding**：低精度量化时用随机舍入替代最近舍入，消除系统性偏置。DeepGEMM 2026-11 加了。

**验证方式**（不要只看 loss）：对同一层分别跑 bf16 与 fp8，看 cos-sim ≥ 0.999、`max_abs_err`，以及在长序列上的误差累积。

---

## 9. Step 8 — 选型与坑

| 库 | 适合 | 注意 |
|---|---|---|
| **DeepGEMM** | MoE grouped GEMM、DeepSeek 形状、SM100 | 只为特定形状优化；SM100-only 之后 SM90 用户要用旧版本 |
| **CUTLASS 4.x** | 需要自定义 epilogue / 混合精度；MXFP8/NVFP4 | Operator API 走 `Sm100 + KernelScheduleAuto`；模板编译慢 |
| **cuDNN Frost** | 消费级 SM120、模型级融合 block | 通过 cuDNN frontend 暴露，定制空间小 |
| **b12x / torch._scaled_mm** | 快速落地、精度要求不高 | 后端选择不透明，fallback 边界碎 |

**真实世界的坑（都来自 vLLM 的 issue/PR）**：

- **E8M0 没 upcast 到 fp32** → CUTLASS block kernel 的 scale 检查失败 → 整层 fallback（PR #47988）；
- **N 不是 128 的倍数** → 块 kernel 不支持（如 DeepSeek 的 `kv_a_proj` N=576）→ 要么 pad N，要么换 kernel；
- **TMA 要求 stride 16B 对齐**，fp8 是 1 字节，行 stride 不满足就崩；
- **多个后端并存**（DeepGEMM / CUTLASS / b12x），"某层为什么慢了"往往是 fallback 造成的，需要打印每个层实际用的 kernel。

---

## 10. 性能检查清单

- [ ] **先分 regime**：M < 64 时你在比带宽，别去看 tensor core 利用率
- [ ] prefill：`sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak > 70%`（fp8 用 `sm__pipe_tensor_op_*` 对应指标）
- [ ] decode：`dram__bytes.sum / elapsed` 是否接近 HBM 带宽（权重只该读一遍）
- [ ] 确认没有隐式的 bf16 副本（`torch.float8` 张量被 `.float()` 过一次就白干了）
- [ ] promotion 次数：每个 `BLOCK_K` 一次，数一下 `FFMA` 指令占比
- [ ] scale 布局：MN-major、TMA 对齐、和 `k_iter*num_stages + stage` 匹配
- [ ] epilogue 与 mainloop 是否重叠（persistent 或 2-stage）
- [ ] 边界：M=1、N=1、K 不是 128 的倍数、空 tail

---

## 11. 一句话路线图

```
bf16 反量化      → 拿到正确性，丢掉 2× 算力
per-tensor fp8   → 拿到 2× 算力，丢掉精度
per-token/channel→ 精度回来，仍是 epilogue 一次乘（W8A8 的主流）
K 维细粒度       → 精度最好，付出 promotion 的 CUDA Core 开销
+ 流水/持久化     → 60–80% 峰值（DeepGEMM 1550 TFLOPS @ H800）
+ SM100 原生 scale→ 消掉 promotion，2× Hopper fp8，MXFP8/NVFP4
+ 上游融合量化    → 把"为了省一次反量化而多付的两次读写"也消掉
```

---

## 参考

- DeepGEMM 官方 README（26/09/30、26/11/26 两个 release 的内容：Mega MoE、stochastic rounding & bias、DeepJIT）：https://github.com/deepseek-ai/deepgemm/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md
- DeepGEMM `fp8_gemm.cuh`（原文引用的 promotion 循环）：https://github.com/deepseek-ai/DeepGEMM/blob/dff6bb6f0bff01c841b44e615c52e7445f8d8ee9/deep_gemm/include/deep_gemm/fp8_gemm.cuh
- DeepGEMM `sm90_fp8_gemm_1d2d.cuh`（scale 的 smem 布局、`WAVE_BLOCK_M`、`shape_k_scales`）：https://forgejo.dev/deepseek-ai/DeepGEMM/src/commit/e38c2e31033dc6880d92eff4977c40f2eb6cff4a/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh
- DeepGEMM 源码走读（1D1D vs 1D2D、1550 TFLOPS、promotion 与 FFMA 交错的历史）：https://cloud.tencent.com.cn/developer/article/2768112
- CUTLASS block-scaled GEMM tutorial（MXFP8 = E4M3 + 每 32 元素的 E8M0）：https://docs.nvidia.com/cutlass/4.8.0/media/docs/operators/tutorials/006_block_scaled_gemm.html
- CUTLASS Blackwell SM100 GEMM 说明（`tcgen05` 7 条指令、2–4× WGMMA、`kind::f8f6f4` = 2× Hopper FP8）：https://raw.githubusercontent.com/bojieli/ai-infra-book/b069b6971faf6c4701b57a8b025462b9f2694b8f/references/outline-checks/2026-09-07/systems-cases/cutlass-blackwell.md
- CUTLASS Blackwell blockwise grouped GEMM 示例代码：https://github.com/mehdi-goli/cutlass-fork/blob/sycl-develop/examples/81_blackwell_gemm_blockwise/81_blackwell_grouped_gemm_groupwise.cu
- vLLM PR #61149（DeepGEMM 2.8.1 / 26-09-30，含 SM90/SM100/SM120 兼容说明）：https://app.semanticdiff.com/gh/vllm-project/vllm/pull/61149/overview
- vLLM PR #47988（E8M0 scale 未 upcast 导致 CUTLASS 整层 fallback）：https://app.semanticdiff.com/gh/vllm-project/vllm/pull/47988/overview
- FlashInfer PR #5523 / #5739（`cake_deepgemm`，SM100a/SM103a 的 FP8/FP4 grouped GEMM，2-CTA prologue 与 early TMA）：https://github.com/flashinfer-ai/flashinfer/pull/5739
- FlashInfer norm API（1×128 block scale 的 column-major TMA 对齐输出）：https://docs.flashinfer.ai/api/norm.html
