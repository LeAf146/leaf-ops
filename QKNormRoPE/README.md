# QKNormRoPE：接口、实现、优化与验证

本 README 集中实现、复现、覆盖和历史验证状态；完整逐配置评分独立见 [benchmark.md](benchmark.md)。11 个阶段是不同优化与功能扩展，不表示性能逐步递增。

## 目录

- [目录结构与入口](#layout)
- [接口与数值契约](#implementation)
- [构建与复现](#reproduction)
- [优化阶段与覆盖范围](#coverage)
- [历史验证状态](#status)
- [优化原理教程](#tutorial)
- [逐阶段 benchmark](benchmark.md)

<a id="layout"></a>
## 目录结构与入口

- `step*/operator.cu`、`common/`：算子 CUDA 实现与 C ABI；`operator.so` 为已有构建产物；各阶段分析保留在对应目录。
- [runtime.py](runtime.py)：Args/Params ctypes ABI、库加载和调用；[dispatch.py](dispatch.py)：step5 的固定配置分派，不依赖测试代码。
- [tuning.json](tuning.json)：既有 RTX4090 grid 测量导出的14项固定默认配置，只保留 dtype/M/D/grid/warps，不实时读取测试目录；未知形状采用 grid0/warps4。这不是其他GPU或所有布局的最优配置。
- [build.sh](build.sh)：构建各阶段动态库，日志写入 [测试结果](../tests/QKNormRoPE/results/)。
- [tests/QKNormRoPE](../tests/QKNormRoPE/README.md)：验证、计时、诊断、Sanitizer、结果生成与原始数据。

<a id="implementation"></a>
## 接口与数值契约

输入FP16/BF16；Q/K每head FP32平方和、eps、gain后窄回输入dtype，再按NeoX half-split或GPTJ interleaved旋转。partial rotary只对前R维旋转，其余保留norm值；V不norm/rope。拆分基线和融合阶段在相同归约树下比较，常规阶段<=2 ULP/rtol=.02 BF16/.003 FP16；低精度cos/sin按cache dtype每步窄化，故与拆分低精度路径一致。

Q head数必须是KV head数整数倍；GQA映射h/(Hq/Hk)。packed原地模式paged=2/q_head_major=2，Q/K/V从一行的qoff/koff/voff读写，gate及padding不改变；paged=1使用seq/cache_pos/block_table间接物理页，并支持K/V FP16/FP8/输入dtype。无效页、非法索引、缺指针由ABI检查拒绝。

<a id="reproduction"></a>
## 构建与复现

```bash
cd /root/cuda_ops/QKNormRoPE
source /root/cuda_ops/env.sh
bash build.sh all
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validation.py --bench
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_variants.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_inplace.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_grid.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_timings.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_fusions.py
MAX_JOBS=1 TORCHINDUCTOR_COMPILE_THREADS=1 flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/benchmark_compile.py
```

PDL真实路径用CUDA12.9编译SM90a，目标Hopper执行：`flock -x /tmp/cuda_ops_gpu.lock python ../tests/QKNormRoPE/validate_pdl.py`；RTX4090入口明确退出，不把交叉编译当运行。QKV投影和attention prologue是自写真实融合路径；WMMA prologue为单query教学映射，不声称成熟FlashAttention性能。

## 测量与限制

CUDA Graph内部事件，5次预热、15/20样本；保存原始样本。结果是热缓存kernel链，不是端到端模型收益。112组grid/warp配置逐位对拍拆分基线。attention融合22组通过；compile对照10组实际运行，但BF16存在编译器重排导致少量严格元素差异，记录normalized L2/maxabs，不能宣称bit-exact。Nsight Compute计数器受ERR_NVGPUCTRPERM，只有Event/nsys可用。

独立纯CUDA驱动的memcheck/racecheck/synccheck/initcheck报告保存在 [测试结果](../tests/QKNormRoPE/results/)，验证所有SM89阶段及投影/attention融合；SM90 PDL待目标硬件。推荐默认step5或step3取决于实际112组测量；prefill和decode需分开选。文档中“14-15x”和2-3%端到端数字不是本机结论。


<a id="coverage"></a>
## 优化阶段与覆盖范围

| 文档优化 | 独立阶段 | 当前验证 |
|---|---|---|
| 物化split、Q/K norm、Q/K rope五kernel | step0_split_five | 编译运行144组 |
| 合并norm/rope两kernel | step1_merged_two | 编译运行144组 |
| block/head单kernel | step2_block_fused | 编译运行144组 |
| warp/head、64bit load/store、五步shuffle | step3_warp_head | 编译运行144组，按相同FP32归约树对拍 |
| packed QKV与[q,gate,k,v]、stride、head-major输出、paged cache | step4_layout_cache | 编译运行含GQA、FP8/FP16/输入dtype cache |
| grid两种顺序、多warp/head block | step5_grid_tuning | 112组严格基线扫描通过 |
| SM90 PDL producer/dependent consumer | step6_sm90_pdl | SM90a编译通过，SM89不运行 |
| NeoX/GPTJ编译期特化、partial rotary | step7_variants | 已实现运行 |
| Gemma gain+1、d64/128/256两级规约 | step7_variants | 已实现运行 |
| YaRN/LongRoPE、mRoPE contiguous/interleaved GPU cache | step7_variants/cache.cu | 54组独立公式检查通过 |
| 与拆分版逐位/ULP一致 | validate_variants.py | 72组<=2ULP，具体bitdiff保留 |
| 向上QKV投影GEMM epilogue融合 | step8_projection_epilogue | 6组正确性与链路计时 |
| 向下attention prologue、Q/K shared直接供MMA | step9_attention_prologue | 16组causal/GQA/d64/128/256正确性与链路计时 |
| torch.compile融合机会对照 | step10_compile_comparison | 10组实际编译执行，记录BF16数值差异，不宣称bitexact |

教程中的部分断言不是硬约束：256维每lane8元素并非物理上装不下；这里按教程实现两warp/head两级规约以展现路径。`m>>=1`与`m/=2`对正整数都能结束，不应将后者描述为死循环。partial rotary未旋转维仍做一次norm，只跳过旋转；不能原样透传未norm输入。

普通 CUDA 阶段输出Q、K、V（step10 编译对照只返回 Q/K，不应与 native 完整 QKV 耗时直接评分）（V不norm/rotate）；paged无效slot跳过，不写越界，7阶段非法page/slot检查通过。整批packed原地84组检查通过。普通/高级融合四项纯CUDA sanitizer均零错误。高级硬件未运行明确记录，不将编译当运行。历史同步清单归档于测试维护目录。


<a id="status"></a>
## 历史验证状态

以下仅描述历史快照，本次目录整理没有重建或重跑 GPU 测试；不能把历史通过直接当作当前改动的运行验收。

已实现11个独立阶段step0..10。可运行基础阶段7个各144组，整批packed inplace84组、拆分基线ULP72组、模型cache54组、grid/warps112组、延迟98组、上下游融合22组、编译器对照10组。普通+高级融合四项纯CUDA sanitizer均零错误。

PDL producer/dependent consumer SM90a交叉编译通过；RTX4090不运行，validate_pdl.py明确输出未执行。所有阶段已有ANALYSIS，本 README 说明模型语义和编译对照的数值差异。

step8 的 packed V 偏移曾修复并重建通过融合验证，7 阶段非法页/slot 跳过检查和默认分派 smoke 有历史记录。原始结果与迁移前同步清单集中于测试目录。

编译对照仅 eager/compile 为 QK-only 同任务；native 写出 QKV，工作量不同。普通阶段默认路径的性能不代表 paged cache、所有模型或布局变体。PDL 仅 SM90a 交叉编译，Hopper 正确性/性能未实测。

<a id="tutorial"></a>
## 优化原理教程

以下保留原教程与参考来源。理论流量、外部库收益、端到端百分比和阈值是调研背景，不是本项目实测；代码示意不替代正式内核。验收以本 README 数值契约和独立 benchmark 为准。

### 0. 问题与形状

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

### 1. Step 0 — 朴素实现（5 个 kernel，两套中间张量）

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

**这一步的价值**：作为对拍基准。它的语义最清楚，后续优化须遵守本项目数值契约，严格逐位一致与容差验证分别记录。

---

### 2. Step 1 — 先合并"同类"：norm 一个、rope 一个（64 → 40 KB）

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

### 3. Step 2 — 单 kernel 融合（40 → 20 KB）：block-per-head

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
    float x = (float)row[i] * s_inv * (float)gamma[i]; // 还须按接口舍入后执行 RoPE
  }
}
```

> 这里的坑：nomalize 后的值要暂存，不能算两遍（一遍写 q、一遍给 rope 用），否则要么重读、要么算两遍。正确做法见 Step 3。

**收益**：40 → 20 KB（读 q+k 10KB，写 q 8KB + k 2KB），launch 1 次。

**问题**：`__syncthreads()` 是 block 级屏障，而每个 block 只处理 128 个元素 = 4 个 warp 里 3.5 个在空转（如果用 128 线程），occupancy 和用满度都很差。

---

### 4. Step 3 — warp-per-head + `shfl` 规约（去掉 smem 和 barrier）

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

### 5. Step 4 — 布局融合：直接杀进 packed QKV 和 KV cache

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

### 6. Step 5 — 调度与启动重叠

到 Step 4，单次执行只剩几百纳秒量级，**launch 和调度成了主要成本**。三条手段：

1. **grid 排布**：`grid = (heads_per_block_group, num_tokens)`，让 block 索引乘的 stride 连续；或者反过来 `grid.x = tokens`。用实测选（取决于 Hq/Hk 的比例）。
2. **PDL（Programmatic Dependent Launch，SM90+）**：在上一个 kernel 还没完全退出时就启动本 kernel 的 prologue（`cudaGridDependencySynchronize` / `cudaTriggerProgrammaticLaunchCompletion`）。SGLang 的模板参数 `kUsePDL` 和 `PDLTriggerSecondary<kUsePDL>()` 就是干这个。
3. **一个 CTA 多个 warp 处理多个 head**（`blockDim = 32 × k`），减少 CTA 数量 → 减少调度开销。

**收益**：小 batch（T ≤ 128）下这是主要收益来源。SGLang 那个 kernel 明确写了适用范围 **1–128 tokens**。

---

### 7. Step 6 — 变体矩阵（决定你到底要写几个 kernel）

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

**head_dim = 256 的写法**：每 lane 处理 8 个元素并非物理上不可行；本项目采用两级规约作为实现选择。做法是**两级**：lane 内先累加，`shfl` 到 warp 级，再跨 warp 用 smem + `__syncthreads`（或 `bar.sync` 部分线程）。SGLang 的 `QKNormRopeKernel` 里写着 `static_assert(kHeadDim <= 256)`，说明 256 是当前支持的上界。

---

### 8. Step 7 — 现实：什么时候不该做（很重要）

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

### 9. Step 8 — 更远：融进上下邻居

- **向上**：融进 QKV 投影 GEMM 的 epilogue。投影刚算出的 Q/K tile 还在 smem 里，直接做 norm + rope 再写出去。cuDNN 的 **Gated Attention Block (SM107/SM100)** 就是这个粒度：一个 `execute()` 里包含 QKV+GATE 投影 GEMM → per-head QK-RMSNorm → RoPE（[文档](https://github.com/nvidia/cudnn-frontend/blob/2ab4b7a6955350a028f1ba66e154823ccde6601e/docs/operations/attention/gated_attention_block.md)）。这是 NVIDIA 的"模型级 fused API"方向。
- **向下**：融进 attention 的 prologue（Q 直接进 smem 给 MMA，不落 HBM）。但要和 FA 的 tiling 对齐，复杂度陡增。

---

### 10. 验证清单

正确性：
- [ ] 与 Step 0 的拆分版 **bit-exact**（SGLang/TRT-LLM 明确把"匹配拆分路径"当验收标准）
- [ ] Neox / GPT-J 两种配对分别对拍（最容易错的一处）
- [ ] `rotary_dim < head_dim`：**未旋转的部分保留 norm 后的值**，不能透传原始输入或被 γ 二次缩放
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
3. `shfl_xor` 少了 `0xffffffff` mask 或步长写错（两种写法对正整数都会终止，须核对循环边界与参与 mask）；
4. 假设 Q 的 stride 是 `Hq*d`，遇到 TP 切分就静默读错行；
5. 忘了一个 head 一个 warp 的前提，head_dim 改成 256 后规约算错。

---

### 参考

- SGLang `sgl-kernel/csrc/moe/fused_qknorm_rope_kernel.cu`（直接来自 TRT-LLM 的模板实现，含 `interleave`、`rotary_dim`、`low`）：https://github.com/sgl-project/sglang/blob/7412ceb4/sgl-kernel/csrc/moe/fused_qknorm_rope_kernel.cu
- SGLang PR #21440（`QKNormRopeKernel` 模板参数、`kHeadDim <= 256`、PDL）：https://github.com/sgl-project/sglang/pull/21440
- SGLang PR #43425（`FusedQKNormRoPEWithCache`、SM100、1–128 tokens、按 cache dtype 对齐的旋转算术）：https://github.com/sgl-project/sglang/pull/43425
- vLLM PR #49744（QK-Norm + mRoPE，两种 section 布局，3 kernel → 1）：https://app.semanticdiff.com/gh/vllm-project/vllm/pull/49744/overview
- vLLM 融合 pass 文档（2–3% 端到端、默认关闭、FP16/BF16、ROCm 不支持）：https://docs.vllm.tw/en/latest/design/fusions/
- 实测 No-Win #1（Qwen3Next `[q,gate,k,v]` 布局，XPU 版默认关）：https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/refs/heads/main/experiments/qwen36-27b-autoround-int4-b70/notes/2026-07-05-qk-norm-rope-fused-spike-no-win.md
- 实测 No-Win #2（27B 上直接读 strided view，无收益）：https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/refs/heads/main/experiments/qwen36-27b-autoround-int4-b70/notes/2026-07-07-qgate-direct-qkrope-no-win.md
- cuDNN Gated Attention Block（SM107/SM100，模型级融合：GEMM → QK-RMSNorm → RoPE）：https://github.com/nvidia/cudnn-frontend/blob/2ab4b7a6955350a028f1ba66e154823ccde6601e/docs/operations/attention/gated_attention_block.md
- SGLang fused kernels 文档（`SGLANG_ENABLE_FUSED_QKNORM_ROPE=0` 开关）：https://docs.sglang.io/docs/sglang-diffusion/fused_kernels
