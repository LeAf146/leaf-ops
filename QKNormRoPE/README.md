# QKNormRoPE：从朴素实现到最优实现

> 逐步优化教程。这个算子的特殊性在于：**kernel 级加速可以很大，端到端收益可能只有 2–3%，甚至为负**。所以最后一节专门讲"什么时候不该做"。

---

## 0. 问题与形状

```
对每个 head h（长度 d = head_dim）：
  q_h ← q_h · rsqrt(mean(q_h²)+eps) · γ_q      # QK-Norm
  k_h ← k_h · rsqrt(mean(k_h²)+eps) · γ_k
  (x_{2i}, x_{2i+1}) ← rotate(x, cos θ_i, sin θ_i)   # RoPE
```

真实模型参数（Qwen3-8B 举例）：`num_heads_q = 32`，`num_heads_kv = 8`，`head_dim = 128`，bf16，36 层。

| 量 | 数值 |
|---|---|
| 每 token 的 Q 行 | 32 × 128 × 2B = **8 KB** |
| 每 token 的 K 行 | 8 × 128 × 2B = **2 KB** |
| 每个 head 行 | 256 B ← **这就是全部矛盾所在** |

256 字节的行意味着：这是一个**小行 + 极低算术强度**的问题，每次 launch 都在搬很少的数据，调度和启动成本占比极高。

---

## 1. Step 0 — 朴素实现（5 个 kernel，两套中间张量）

```python
q, k, v = split(qkv)                    # kernel 1：一次全量读 + 三次写
q_n = rms_norm(q.view(T, Hq, d))        # kernel 2：读 8KB/token，写 8KB/token
k_n = rms_norm(k.view(T, Hk, d))        # kernel 3：读 2KB，写 2KB
q_r = rope(q_n, cos, sin)               # kernel 4：读 8KB，写 8KB
k_r = rope(k_n, cos, sin)               # kernel 5：读 2KB，写 2KB
```

**流量**（每 token，按上面的形状）：

| kernel | 读+写 |
|---|---|
| split | 12 + 12 KB |
| rms_norm(q) | 8 + 8 |
| rms_norm(k) | 2 + 2 |
| rope(q) | 8 + 8 |
| rope(k) | 2 + 2 |
| **合计** | **~64 KB/token** |

5 次 launch，3 个中间张量（`q_n`、`k_n`、以及 split 出来的 q/k/v）。

**这一步的价值**：作为对拍基准。它的语义最清楚，后面所有的优化都必须和它 bit-exact（或至少在 1 ULP 内）。

---

## 2. Step 1 — 先合并"同类"：norm 一个、rope 一个（64 → 40 KB）

Q 和 K 的 norm 完全同构，只是 γ 不同、head 数不同。合并成一个 kernel，用 grid 上的 head 索引区分：

```cuda
// grid = T × (Hq + Hk)，每个 block 一个 head
int h = blockIdx.y;              // 0..Hq-1 → q 的分支；Hq..Hq+Hk-1 → k 的分支
const T* base = (h < Hq) ? q : k;
const T* gamma = (h < Hq) ? q_w : k_w;
```
同理会 rope 也可以合成一个。

**收益**：64 → 40 KB（split 的 24KB 被省掉，因为可以直接从 packed qkv 读），launch 5 → 2。

**为什么还不够**：norm 和 rope 读的是**同一份 head 行**。norm 读完写回 HBM，rope 立刻再读一遍——这一来一回是纯浪费，而这行只有 256 字节，本来放得进寄存器。

---

## 3. Step 2 — 单 kernel 融合（40 → 20 KB）：block-per-head

数学前提：norm 需要对整行（128 元素）做规约，RoPE 只需要**同一行内**的成对元素。同一份数据、同一次驻留 → 必然能融。

最直观的写法：一个 block 负责一个 head，128 线程 = 每线程 1 元素。

```cuda
__global__ void fused_qk_norm_rope(T* out, const T* in, int heads, int d,
                                   const T* gamma, const int* pos, float base, float eps) {
  __shared__ float s_inv;
  int t = blockIdx.x, h = blockIdx.y;
  const T* row = in + ((int64_t)t * heads + h) * d;

  float ss = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) ss += (float)row[i] * (float)row[i];
  ss = block_reduce_sum(ss);
  if (threadIdx.x == 0) s_inv = rsqrtf(ss / d + eps);
  __syncthreads();

  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float x = (float)row[i] * s_inv * (float)gamma[i] * (float)row[i] /*bug: 见下*/;
  }
}
```

> 这里的坑：nomalize 后的值要暂存，不能算两遍（一遍写 q、一遍给 rope 用），否则要么重读、要么算两遍。正确做法见 Step 3。

**收益**：40 → 20 KB（读 q+k 10KB，写 q 8KB + k 2KB），launch 1 次。

**问题**：`__syncthreads()` 是 block 级屏障，而每个 block 只处理 128 个元素 = 4 个 warp 里 3.5 个在空转（如果用 128 线程），occupancy 和用满度都很差。

---

## 4. Step 3 — warp-per-head + `shfl` 规约（去掉 smem 和 barrier）

`head_dim = 128`，一个 warp 32 lane → **每 lane 4 个元素**，一次 64-bit 向量 load。规约用 5 步 `__shfl_xor_sync`，不需要 smem，不需要 `__syncthreads`：

```cuda
template <int HEAD_DIM, bool IS_NEOX, bool USE_PDL, typename T>
__global__ void fused_qk_norm_rope_warp(
    T* __restrict__ q, T* __restrict__ k,
    const T* __restrict__ q_weight, const T* __restrict__ k_weight,
    const int64_t* __restrict__ cos_sin_cache, const int* __restrict__ pos,
    int num_q_heads, int num_kv_heads, int rotary_dim, float base, float eps) {
  constexpr int VEC = 4;                       // 128/32
  const int lane  = threadIdx.x & 31;
  const int warp  = threadIdx.x >> 5;
  const int head  = blockIdx.x * (blockDim.x / 32) + warp;
  if (head >= num_q_heads + num_kv_heads) return;

  const bool is_q = head < num_q_heads;
  const int  hid  = is_q ? head : head - num_q_heads;
  T*         row  = (is_q ? q : k) + ((int64_t)blockIdx.y * (is_q ? num_q_heads : num_kv_heads) + hid) * HEAD_DIM;
  const T*   w    = is_q ? q_weight : k_weight;

  // 1) load + Σx²
  pack4 v = load64(row + lane * VEC);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < VEC; ++j) ss += float(v[j]) * float(v[j]);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, m);
  const float inv = rsqrtf(ss / HEAD_DIM + eps);      // warp 内所有 lane 都有同一个值

  // 2) normalize（就地，寄存器里）
  pack4 n;
#pragma unroll
  for (int j = 0; j < VEC; ++j) n[j] = (T)(float(v[j]) * inv * float(w[lane * VEC + j]));

  // 3) RoPE
  const int64_t* cs = cos_sin_cache + (int64_t)pos[blockIdx.y] * rotary_dim;
  // Neox（half-split）：i 与 i + d/2 配对；interleave(GPT-J)：i 与 i+1 配对
  ...
  store64(row + lane * VEC, n);
  if constexpr (USE_PDL) PDLTriggerSecondary();         // 见 Step 5
}
```

**三个关键点**：

1. **`shfl_xor` 5 步替代 smem 规约**：延迟从 `~30 周期 + 两次 syncthreads` 降到 `5 × ~10 周期`，且完全没有 barrier。这是"每 head 一个 warp"最大的收益。
2. **原地写回**：`row` 既是输入也是输出，省掉一个中间张量。
3. **规约的宽度上限**：`d ≤ 32 × VEC`。VEC=4 时 d ≤ 128。**head_dim 128 是甜点，256 需要两级规约**（warp 内 + smem 跨 warp，见 Step 7）。

**收益**：kernel 级相对 Step 2 通常 2–3×（因为消除了 barrier 和无效线程）。

---

## 5. Step 4 — 布局融合：直接杀进 packed QKV 和 KV cache

前面都在假设 Q/K 是独立的 `[T, H, d]` 张量。真实模型不是：

- 投影出来的是 **packed QKV**（`[T, (Hq+2Hk)·d]`，甚至是 Qwen3Next 那种 `[q, gate, k, v]` 四段布局）；
- 行 stride 往往不是 `Hq·d`（有 TP 切分、有 padding）；
- **K 可能要直接写进 paged KV cache**，而不是写回一个连续 buffer 再 scatter。

所以最优形态的签名一般是这样的（SGLang/TRT-LLM 版）：

```cuda
template <int head_dim, bool interleave>
__global__ void fusedQKNormRopeKernel(
    __nv_bfloat16* qkv,              // [num_tokens, (Hq+Hk+Hv)*head_dim] 原地
    int num_heads_q, int num_heads_k, int num_heads_v,
    const __nv_bfloat16* q_weight, const __nv_bfloat16* k_weight,
    float base, const int* position_ids,
    float low,                       // yarn 的 attention_factor
    int rotary_dim);                 // 部分旋转：rotary_dim ≤ head_dim
```

注意几个参数就是"布局知识"的浓缩：

- `head_dim` 是模板参数 → 编译期展开、地址计算变成常量偏移；
- `interleave` 是模板参数 → Neox 与 GPT-J 两种配对方式各走一条分支，**没有运行期判断**；
- `rotary_dim` 是运行期参数 → 支持"部分旋转"（Qwen 系列常见 `rotary_dim < head_dim`）；
- `low` → yarn 的长度外推缩放；
- `position_ids` 是指针 → 支持 batched/varlen 的位置。

**写 KV cache 的额外一层**：K 的输出目标是 `k_cache[block_table[t][blk], slot, hid, :]`，间接寻址 + paged 布局。SGLang 的 `FusedQKNormRoPEWithCache<kUsePDL, CacheT>` 就是把它做成模板参数 `CacheT`，一次写完，不产生中间 buffer。

**收益**：省掉"split（24KB）+ 一次 reshape/copy（20KB）"，回到约 10–12 KB/token 的净流量。相对 Step 0 累计约 **5–6×**（kernel 级）。

---

## 6. Step 5 — 调度与启动重叠

到 Step 4，单次执行只剩几百纳秒量级，**launch 和调度成了主要成本**。三条手段：

1. **grid 排布**：`grid = (heads_per_block_group, num_tokens)`，让 block 索引乘的 stride 连续；或者反过来 `grid.x = tokens`。用实测选（取决于 Hq/Hk 的比例）。
2. **PDL（Programmatic Dependent Launch，SM90+）**：在上一个 kernel 还没完全退出时就启动本 kernel 的 prologue（`cudaGridDependencySynchronize` / `cudaTriggerProgrammaticLaunchCompletion`）。SGLang 的模板参数 `kUsePDL` 和 `PDLTriggerSecondary<kUsePDL>()` 就是干这个。
3. **一个 CTA 多个 warp 处理多个 head**（`blockDim = 32 × k`），减少 CTA 数量 → 减少调度开销。

**收益**：小 batch（T ≤ 128）下这是主要收益来源。SGLang 那个 kernel 明确写了适用范围 **1–128 tokens**。

---

## 7. Step 6 — 变体矩阵（决定你到底要写几个 kernel）

| 维度 | 取值 | 实现方式 |
|---|---|---|
| 配对顺序 | Neox（half-split）/ GPT-J（interleaved） | 模板参数，两条独立代码路径 |
| 旋转宽度 | `rotary_dim = head_dim` / `< head_dim` | 运行期参数 |
| 位置编码外推 | 无 / yarn（`low`）/ LongRoPE | 运行期参数或模板 |
| 多模态 | mRoPE，`section = [T, H, W]` 三种切分 | 见下 |
| Norm 变体 | RMSNorm / **Gemma 式 `(1+γ)`** | 模板参数 |
| head_dim | 64 / 128（甜点）/ **256（需两级规约）** | 模板 + static_assert |

**mRoPE 是个真正的坑**（vLLM PR #49744）：Qwen3-VL 这类模型把 head 维切成 T/H/W 三段，各用不同的 θ。而且 section 布局有两种：

```
contiguous : [T...T  H...H  W...W]
interleaved: [T H W ... T T]
```

两者生成 cos/sin 的顺序完全不同，**混了就是静默错误**（结果看起来"有点像"，但 perplexity 缓慢变差）。

**head_dim = 256 的写法**：一个 warp 装不下 8 个元素/线程还要规约。做法是**两级**：lane 内先累加，`shfl` 到 warp 级，再跨 warp 用 smem + `__syncthreads`（或 `bar.sync` 部分线程）。SGLang 的 `QKNormRopeKernel` 里写着 `static_assert(kHeadDim <= 256)`，说明 256 是当前支持的上界。

---

## 8. Step 7 — 现实：什么时候不该做（很重要）

这个算子的"收益神话"经不起端到端检验，两个真实数据点：

**（1）vLLM 官方数字**：`enable_qk_norm_rope_fusion` 的端到端增益 **2–3%，默认关闭**，只在低 `num_tokens` 生效。原因：prefill 时这些 kernel 本来就只占几个百分点；而且它挡住了 Inductor 自己的融合机会。

**（2）两个独立的"no-win" 实测**（社区记录）：
- Qwen3Next 的布局是 `[q, gate, k, v]`，通用实现假设 `[q, k, v]`，需要专门改；作者写了一个 XPU 版本，**实测无收益**，最终默认关闭（`VLLM_XPU_QWEN3NEXT_FUSED_QK_ROPE=1` 才开）。
- 另一个 27B 模型上的 spike：把 split → norm → rope 融成一个 kernel，读写直接 strided view，结论同样是 **No-Win**。

**所以判断标准应该是**：

| 场景 | 该融合吗 |
|---|---|
| 长 prefill（T ≥ 4096） | 融，但收益 <1%，别指望 |
| 短 extend / decode（T ≤ 128） | 收益最大，值得做（launch 占比高） |
| 中间层数极多的小模型 | 收益按层数放大，值得 |
| 已经在用 torch.compile 且有别的融合 | 可能为负，先量再动 |

**汇报时别说"14–15×"**：那是小 batch 下 kernel 自身的数字，不是端到端。

---

## 9. Step 8 — 更远：融进上下邻居

- **向上**：融进 QKV 投影 GEMM 的 epilogue。投影刚算出的 Q/K tile 还在 smem 里，直接做 norm + rope 再写出去。cuDNN 的 **Gated Attention Block (SM107/SM100)** 就是这个粒度：一个 `execute()` 里包含 QKV+GATE 投影 GEMM → per-head QK-RMSNorm → RoPE（[文档](https://github.com/nvidia/cudnn-frontend/blob/2ab4b7a6955350a028f1ba66e154823ccde6601e/docs/operations/attention/gated_attention_block.md)）。这是 NVIDIA 的"模型级 fused API"方向。
- **向下**：融进 attention 的 prologue（Q 直接进 smem 给 MMA，不落 HBM）。但要和 FA 的 tiling 对齐，复杂度陡增。

---

## 10. 验证清单

正确性：
- [ ] 与 Step 0 的拆分版 **bit-exact**（SGLang/TRT-LLM 明确把"匹配拆分路径"当验收标准）
- [ ] Neox / GPT-J 两种配对分别对拍（最容易错的一处）
- [ ] `rotary_dim < head_dim`：**未旋转的那部分必须原样透传**，不能被 γ 二次缩放
- [ ] mRoPE 的 contiguous / interleaved 两种 section 布局
- [ ] GQA：`Hq ≠ Hk`，KV cache 写 index 用 block_table 间接寻址
- [ ] Gemma 变体：`(1 + γ)` 而不是 `γ`

性能：
- [ ] 分别测 T ∈ {1, 8, 64, 128, 512, 4096, 16384}
- [ ] 与"3 个拆分 kernel"的**端到端**对比（不是 kernel 对比）
- [ ] ncu：`launch__duration` 与 kernel 自身时间之比（判断是否 launch-bound）

常见错误：
1. γ 缩放了两遍（norm 一次、rope 前又一次）；
2. cos/sin cache 用 fp32 算但旋转用 fp16 做，和拆分版差 20% 元素；
3. `shfl_xor` 少了 `0xffffffff` mask 或步长写错（`m >>= 1` 写成 `m /= 2` 在 m=1 时死循环）；
4. 假设 Q 的 stride 是 `Hq*d`，遇到 TP 切分就静默读错行；
5. 忘了一个 head 一个 warp 的前提，head_dim 改成 256 后规约算错。

---

## 参考

- SGLang `sgl-kernel/csrc/moe/fused_qknorm_rope_kernel.cu`（直接来自 TRT-LLM 的模板实现，含 `interleave`、`rotary_dim`、`low`）：https://github.com/sgl-project/sglang/blob/7412ceb4/sgl-kernel/csrc/moe/fused_qknorm_rope_kernel.cu
- SGLang PR #21440（`QKNormRopeKernel` 模板参数、`kHeadDim <= 256`、PDL）：https://github.com/sgl-project/sglang/pull/21440
- SGLang PR #43425（`FusedQKNormRoPEWithCache`、SM100、1–128 tokens、按 cache dtype 对齐的旋转算术）：https://github.com/sgl-project/sglang/pull/43425
- vLLM PR #49744（QK-Norm + mRoPE，两种 section 布局，3 kernel → 1）：https://app.semanticdiff.com/gh/vllm-project/vllm/pull/49744/overview
- vLLM 融合 pass 文档（2–3% 端到端、默认关闭、FP16/BF16、ROCm 不支持）：https://docs.vllm.tw/en/latest/design/fusions/
- 实测 No-Win #1（Qwen3Next `[q,gate,k,v]` 布局，XPU 版默认关）：https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/refs/heads/main/experiments/qwen36-27b-autoround-int4-b70/notes/2026-07-05-qk-norm-rope-fused-spike-no-win.md
- 实测 No-Win #2（27B 上直接读 strided view，无收益）：https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/refs/heads/main/experiments/qwen36-27b-autoround-int4-b70/notes/2026-07-07-qgate-direct-qkrope-no-win.md
- cuDNN Gated Attention Block（SM107/SM100，模型级融合：GEMM → QK-RMSNorm → RoPE）：https://github.com/nvidia/cudnn-frontend/blob/2ab4b7a6955350a028f1ba66e154823ccde6601e/docs/operations/attention/gated_attention_block.md
- SGLang fused kernels 文档（`SGLANG_ENABLE_FUSED_QKNORM_ROPE=0` 开关）：https://docs.sglang.io/docs/sglang-diffusion/fused_kernels
