# W8A8 block FP8 GEMM：实现、教程与验证

> 本文包含算子教程、接口契约、阶段覆盖和历史验证状态。逐阶段性能评分与完整配置数据独立保留在 [benchmark.md](benchmark.md)。
> 以下优化章节用于解释实现思路；外部供应商的峰值、收益和版本信息属于调研背景，不是本机实测。项目在 RTX 4090 / SM89 的真实结果、回退候选与未运行架构均按证据单独标注。


## 本文导航

测试和复现入口见 [tests/w8a8_block_fp8_matmul/README.md](../tests/w8a8_block_fp8_matmul/README.md)。

- [算子语义与构建入口](#implementation)
- [阶段覆盖](#coverage)
- [历史验证状态与限制](#status)
- [当前实测建议](#recommendation)
- [逐阶段 benchmark 与评分](benchmark.md)
- [W8A8 优化教程](#tutorial)

<a id="tutorial"></a>

---

## W8A8 优化教程

> 本节中的供应商峰值、外部库收益、时间线版本和建议阈值仅作教程背景；本项目实测请看后面的验证说明与独立 benchmark。

### 0. 问题与两种 regime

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


<a id="implementation"></a>
## 算子语义、接口与构建


### 语义

C[M,N]=A[M,K]×B[N,K]^T。A/B以E4M3保存，累加FP32，输出BF16或FP16。输入以行优先物理形式储存A[M,Kp]、B[Np,Kp]，B每行对应一个输出channel；逻辑GEMM列乘K。mode0 tensor scale，mode1 `sa[M], sb[N]`，mode2 `sa[K/128,Mpad]` 与 `sb[K/128,Nblockpad]`。block scale的scale乘积只对一个K128片段有效，必须分段promotion。

K pad至128、Npad至128（FP8本机mma fragment沿32K、N块可128尾），输入pad为FP8 0且invalid输出predicated。输出类型和activation在统一接口传入，bias加在累加及scale之后；原生FP8输出epilogue另外可做amax/scale/随机舍入。零K输出零，再处理bias/activation。输出累加工作区FP32。

FP8 E4M3离散输入对其未舍入FP64点积的验收：相对输出矩阵范数<0.006，cosine参考通常>=.999，且每项误差受输入绝对乘积和界限约束；窄输出舍入比较另保留严格逐元素差异数。FP32累加误差在结果近零处相对误差不稳定，故逐元素mismatch统计不单独作为失效判据。NVFP4按cos及绝对/归一化误差独立记，不拿FP8门槛冒充精度。

### 19 阶段

step00到05是量化模式/通用mma主链；step06实现量化、E8M0和旋转，step07 NVFP4打包，两者是预处理算子；step08 AddRMSNorm/SiLU/Attention融合；step09是真实SM89双缓冲promotion流水；step10/18是Hopper TMA/WGMMA (18还让SFA/SFB也经TMA)，step11到14为Blackwell groupwise、MXFP8、NVFP4和直接两级scale GEMM；step15为量化前Hadamard融合；step16为FP8输出、bias、随机舍入epilogue；step17为decode权重复用。

### 环境和一键复现

```bash
cd /root/cuda_ops/w8a8_block_fp8_matmul
# 构建入口在算子目录；验证、计时与结果工具位于 tests/w8a8_block_fp8_matmul
source /root/cuda_ops/env.sh
bash build_sm89.sh
bash build_arch.sh
bash build_four_tma.sh
bash build_nvfp4_native.sh
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_quant.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_nvfp4.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fusions.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fused_rotation.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_fp8_output.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_decode.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/benchmark_matched.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/benchmark.py --stage step17_decode_weight_reuse
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validate_epilogue.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/sanitizer_driver.py
python ../tests/w8a8_block_fp8_matmul/document_results.py
bash verify_arch.sh
```

SM89原生路径mma.sync被SM89执行；SM90 Hopper和SM100 Blackwell工具链为CUDA12.9，目标架构特化必须在同代GPU使用`verify_arch.sh`完成运行正确性/性能。当前4090的verify_arch只报告NOT_EXECUTED。四TMA专用SM90 runner要求D兼容和TMA对齐；NVFP4 native operator验证接口只允许SM100及tile对齐形状。

### 性能

`benchmark_matched.py`以同样M/N/K、dtype、scale模式和预热/事件方法比较stage00-05/09。`benchmark.py --stage step17_decode_weight_reuse`只测M1/M8 decode；其余stage提供M1至M4096 prefill。额外量化/旋转/attention融合保留独立kernel时间；完整量化+GEMM应用端到端应把量化/变换和GEMM相加，而不误把只计GEMM的延迟当整个W8A8层。`../tests/w8a8_block_fp8_matmul/results` 保留原始样本和相对误差、scale归一化误差、吞吐计算。

4090 NCU计数器受宿主权限ERR_NVGPUCTRPERM限制，不能测DRAM/HMMA/MUFU active。PCIe、权重从HBM次数、供应商峰值是理论/外部数据，不作为实测结论。推荐preill/decode由匹配计时结果决定；下一优化阶段若退化仍保留并标注。

NVIDIA CUTLASS源版本固定nvidia-cutlass4.2.0.0 wheel，已使用的67/72/81 example和headers原许可证完整保留，来源见vendor/SOURCE.md。步骤是本地可复现固定实例化，不在构建时自动下载上游源。


<a id="coverage"></a>
## 阶段覆盖与数值契约


状态：SM89 阶段为实机，SM90/SM100 阶段为架构编译，未在4090运行。没有把编译成功写成运行正确。原始 README 原样保留，步骤实现和实测由下表定位。

| README项目 | 阶段 | 实际代码与证据 |
|---|---|---|
| §1 朴素BF16反量化+cuBLAS | step00 | A/B实际物化BF16、FP32输出累加workspace、cuBLAS FP32 compute；54组通过 |
| §2 FP8 mma同步量化、per tensor scale | step01 | SM89原生mma.sync m16n8k32 E4M3，FP32 accum，输出epilogue统一scale；18组通过 |
| §3 per-token/per-channel | step02 | scale与K无关，epilogue外积缩放；18组通过 |
| §4 1x128 A、128x128 B promotion | step03 | 每K128四次K32 mma后分别FFMA promotion；18组通过 |
| §5 persistent CTA loop | step04 | grid限2 CTA/SM并循环16x32输出tile；保留配对性能数据 |
| §5 L2 swizzle | step05 | 8个M tile置换共享B权重驻留；tail解码有效；实测候选 |
| §5 SM89流水与promotion overlap | step09 | cp.async double buffer A/B tile，K128 promotion与预取重叠；18组通过并配对计时 |
| §5 scale MN布局、TMA、WGMMA warp specialization | step10 | CUTLASS67修改ScaleGranularityN=1、SM90 cooperative WGMMA/TMA、全局A/B blockscale；SM90a编译 |
| §5 scale四数据均TMA | step18 | CUTLASS67真实collective在source override中将SFA/SFB TMA阈值改为各自满足；B scale扩展MN-major，4 operand共同TMA pipeline；SM90a编译 |
| §5 n-stage、epilogue | step10/18 | CUTLASS pipeline由shared carveout自动推导 stages；fusion bias/activation/amax/aux原生runner。没有宣称明确mainloop/epilogue overlap实机，CUTLASS schedule中输出流水为目标架构待验 |
| §5 promotion FFMA interleave | step03,10,18 | SM89 `fmaf`多个累加链；Hopper上游CUTLASS实现及CUDA12.9交错编译；保留SASS供审阅 |
| §5 decode权重流量最小 | step17 | M<=8，一warp一个N channel，四路K向量复用B供至8行；10组FP16/BF16验证与计时 |
| §6 tcgen05/TMEM原生block-scaled | step11 | CUTLASS81真实SM100 groupwise FP8软件scale promotion、Cluster2x1、tcgen05/TMEM；与step12/13原生硬件scale分开，SM100a编译 |
| §6 E8M0 MXFP8 | step12 | CUTLASS72c从FP8×FP4 runner特化为E4M3×E4M3 MXFP8/E8M0 scale，SM100a编译 |
| §6 NVFP4 E2M1 / scale factor | step13 | CUTLASS72b真实原生NVFP4 tcgen05/TMEM，SM100a编译 |
| §6 原生block-scaled two-level FP4 GEMM | step14 | 对照CUte/SFA布局，预打包E2M1+E4M3 block+全局FP32 scale直接传入GemmUniversalAdapter；SM100a接口编译，目标机验证脚本待运行 |
| §6 上游AddRMSNorm/SiluAndMul/Attention融合量化 | step08 | 单CTA将Add+RMS或SiluAndMul直接输出E4M3和MN-major1x128scale；QK online-softmax-PV直接输出FP8。24组直接接stage03 GEMM通过 |
| §7 E8M0 upcast | step06 | E8M0 byte到FP32，254 finite exponent/255 NaN；included 134组边界检查 |
| §7 paired Hadamard | step15 | upstream CTA共享数组做带固定正负号的128点Hadamard，A和权重同旋转；12组对照原始GEMM cosine>=.999 |
| §7 NVFP4两级scale | step07/14 | 实际半字节E2M1 nearest pack、block E4M3、全局FP32 secondary scale，10组RoundTrip；直接原生block MMA于14编译 |
| §7 stochastic rounding | step06/16 | FP8随机最近邻以uniform概率选择相邻可表示数；均值/固定seed和MMA epilogue bias后随机写回；输出10组通过 |
| §10 prefill tensor utilization | benchmark_matched | 实际CUDA-event、TFLOP/s粗算来自实测elapsed，仅标算法吞吐；ncu指标权限ERR_NVGPUCTRPERM，无法报告HMMA/DRAM counters |
| §10 decode HBM权重流量 | step17 | 小M权重复用独立kernel，运行验证与benchmark；L1/L2 hit/DRAM量无权限实测 |
| §10 tail、M=1/N=1/K非128、N=576、空输出 | validation + nvfp4 + epilogue | base54+五个stage18各18，异质对齐场景与量化134及EPILOGUE54，均记录 |

本 README 的教程章节是供应商宣称峰值或外部历史报告，作为理论/外部事实，不伪造成AutoDL实测。README未提出多卡/分布式优化；故没有单卡方法因多卡理由排除。所有实际CTA集群保留目标SM90/SM100编译阶段。


<a id="status"></a>
## 历史验证状态与限制


19个独立stage已完成实现、构建与对应验证范围的验收。所有当前SM89可运行阶段已实机；SM90/SM100专属路径仅交叉编译，不宣称目标运行正确或性能达标。

实机最终结果：基础矩阵7阶段162条，量化/E8M0/随机/Hadamard134条，NVFP4两级scale10条，上游三融合24条、融合旋转12条、FP8输出+bias+随机舍入10条、decode10条、epilogue54条；匹配性能90条、完整量化+GEMM pipeline16条。strict mismatch与数值界限均保留。全四项安全检查包含decode与NVFP4解码均零错误、零warnings。

架构编译：SM90 groupwise WGMMA/TMA及四TMA布局；SM100 groupwise、MXFP8、NVFP4及真实两级NVFP4 native interface全部成功。record_evidence生成目标机器码摘要和二进制SHA，不当作实机证据。verify_arch.sh在当前SM89明确打印NOT_EXECUTED。


<a id="recommendation"></a>
## 实测建议与性能解释


基于RTX4090/SM89本项目的CUDA Graph内部event计时；完整样本在../tests/w8a8_block_fp8_matmul/results/gemm-matched-timings.json、融合 pipeline 与 decode 结果文件。热缓存、固定输入，不等同整模型吞吐。所有阶段保留，包括回退的persistent/swizzle和SIMT decode候选。

| BF16、K1024 | 朴素BF16反量化+cuBLAS | per-tensorFP8 | per-token/channelFP8 | block128FP8 | persistent | L2 swizzle | async流水 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1,N128 | 0.007168 ms | 0.007168 | 0.008000 | 0.009280 | 0.010048 | 0.010240 | 0.008192 |
| M8,N576 | 0.012288 ms | 0.008192 | 0.008192 | 0.010368 | 0.010240 | 0.011008 | 0.008192 |
| M128,N1024 | 0.014336–0.015360 ms | 0.009312 | 0.009216 | 0.012512 | 0.012640 | 0.013408 | 0.011968 |
| M1024,N1024 | 0.030464–0.030720 ms | 0.057248 | 0.056320 | 0.060160 | 0.077568 | 0.082688 | 0.069472 |
| M4096,N1024 | 0.087040–0.089088 ms | 0.185248 | 0.184320 | 0.190368 | 0.301056 | 0.320768 | 0.267968 |

朴素一列给三个scale mode对应的范围，因为反量化语义不同。比较加速比应按同mode取基线，逐阶段ANALYSIS已附表。

当前SM89形状推荐：
- 接口输入若已经是block128量化且M<=128，优先实测step09_async_pipeline；例M8,N576比同模式基线约1.5x，M128,N1024约1.28x。M1,N128仍慢于基线，应保留选择而非静默换实现。
- per-token/channel与per-tensor是不同量化契约，不能为速度把block128降为tensor；满足契约时M8/N576的stage01/02约1.5x基线。
- 大prefill（当前M1024/4096,NK1024）由cuBLAS基线更快。本项目自写16x32 MMA tile粒度小、global operand装载冗余和标量scale提升占比高。persistent两CTA/SM限制并行度，swizzle不能补偿；step09改善step05但没胜过成熟cuBLAS。完整代码均保留，不将最后优化自动标成最优。
- step17用SIMT在warp中复用权重，M8,N576约0.02048ms，当前不推荐；它证实decode专用的字节复用并不自动胜过SM89矩阵核。M1,N128约0.008384ms也未胜出。
- 上游融合的量化/旋转和完整量化+GEMM分别有原始计时16条；选型应包含这一成本。量化/FP8输出/F4打包的独立开销已随验证保存。
- Hopper/Blackwell阶段没有本机性能推荐。所有数据仅为交叉编译证据及设计；目标硬件执行verify_arch.sh后方可比较。厂商1550TFLOPS等数据不作为本项目结果。

精度说明：FP8输出和原矩阵比较至少cos0.999；量化后点积与FP64参考同时记录max_abs、normL2及绝对乘积和归一化误差。接近0的元素可能relative error大，严格mismatch统计已保存；不能声称逐位等于BF16 cuBLAS。NVFP4信息损失更明显，其round-trip/nearest-code正确性和实际cos独立记录；不宣称达到FP8精度门槛。
