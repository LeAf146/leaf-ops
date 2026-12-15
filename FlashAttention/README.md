# FlashAttention：从朴素实现到最优实现

> 逐步优化教程。每步：**瓶颈在哪 → 改成什么 → 收益估算 → 怎么验证 → 为什么还不够**。
> 终点按 2026-12 的实际状态写：FA4 在 Blackwell 上已是 stride/默认 backend，但仍是 `fa4-v4.0.0.beta*` 预发布（见 §9）。

---

## 0. 约定与 roofline

单头 attention，`Q,K,V ∈ R^{N×d}`：

```
S = α Q Kᵀ        α = 1/√d
P = softmax(S)    （行方向）
O = P V
```

取 N = 8192, d = 128, bf16。

| 量 | 数值 |
|---|---|
| 计算量 | 4N²d = 34.4 GFLOP |
| S 矩阵大小 | N² × 2B = **134 MB / 头** |

| GPU | 纯算 34.4 GFLOP | 朴素版要搬 4×134 MB = 537 MB |
|---|---|---|
| H100 | 35 µs | **160 µs**（3.35 TB/s） |
| B200 | 7.6 µs | 67 µs（8 TB/s） |

一句话：**朴素版是 memory-bound，差 4.6 倍**。FlashAttention 的全部工作就是把 537 MB 压到 O(Nd) = 2 MB，让它变成 compute-bound。而到了 Blackwell，compute-bound 又变成了"非矩阵单元 bound"，这是 §7 的主题。

---

## 1. Step 0 — 朴素实现（三个 kernel，S/P 落 HBM）

```cuda
// 1) S = QK^T * alpha   → 写 N×N
__global__ void gemm_qk(const T* Q, const T* K, float* S, int N, int d, float alpha);
// 2) softmax 行方向（两趟或 online，但中间结果落 HBM）
__global__ void softmax(const float* S, T* P, int N);
// 3) O = PV
__global__ void gemm_pv(const T* P, const T* V, T* O, int N, int d);
```

**为什么错**：S 和 P 各 134 MB/头，一次写入一次读出，加上 softmax 内部要 rowmax 和 rowsum 两趟，实际往返更多。而且 N 一大就 OOM（N = 128K 时 S 是 32 GB）。

**这一步的价值**：作为正确性参考（尤其是 online softmax 的等价性验证）。写完别删。

---

## 2. Step 1 — 分块：不落 S（但只适用于小 N）

把 Q 切成 M×d 的 tile 常驻，一次把**所有** K/V 装进 smem，一整个 softmax 在片上完成：

```cuda
__shared__ T Ks[N_MAX * d], Vs[N_MAX * d];
load_all(K, Ks); load_all(V, Vs);
// 对每个 Q tile：
S_tile = Q_tile @ Ksᵀ;              // 留在寄存器/smem
P_tile = softmax(S_tile);           // 完整 softmax，因为没有下一块 K 了
O_tile = P_tile @ Vs;
```

**收益**：S/P 完全不落 HBM，流量降到 O(Nd)。

**为什么不够**：smem 只有 228 KB（H100）。N×d×2B×2（K+V）= 8192×128×2×2 = 4 MB，装不下。所以必须沿 N 方向**流式**遍历 K/V —— 而流式就意味着 softmax 不能用"先看全部再归一化"的写法。这就逼出 Step 2。

---

## 3. Step 2 — online softmax（算法的核心）

把一个块的局部 softmax 逐步合并。维护三个状态：running max `m`、running 分母 `l`、累加器 `O`：

```
来一块 K_j：
  S_j  = α Q K_jᵀ
  m'   = max(m, rowmax(S_j))
  P_j  = exp(S_j - m')                 ← 用新 max，不用旧 max
  l    = l * exp(m - m') + rowsum(P_j) ← 修正常数也要跟着改
  O    = O * exp(m - m') + P_j V_j     ← 只有这一步需要旧状态 rescale
  m    = m'
最后：O /= l
```

**为什么等价**：softmax 对每行整体减常数不变。blockwise 版本只是把这个常数选成"到目前为止的最大值"，并记录一个乘性修正因子。数学上严格等价，坑在 **fp32 精度**（m 与 S 相减丢精度，必须在 fp32 里做）。

**收益**：S/P 完全片上，流量 O(Nd)。到这一步，注意力已经从 memory-bound 变成 compute-bound。

**验证**：与 Step 0 的 fp32 参考比 `max_abs_err`；N 取非 2 的幂（如 1000）验证分块边界。

**为什么还不够**：现在是最慢的 compute-bound 版本——所有指令串行，smem/寄存器反复搬，MMA 在等 softmax，softmax 在等 MMA。

---

## 4. Step 3 — 片上流水：Q 常驻 + K/V 双缓冲（SM80 形态）

```cuda
// 一行 Q tile 由 4 个线程负责（d=128 → 每线程 32 个元素）
for (int j = 0; j < num_kv_tiles; ++j) {
  cp_async(Ks[j % 2], K + ...);          // 双缓冲：算 j 块时预取 j+1
  cp_async(Vs[j % 2], V + ...);
  cp_async_commit(); cp_async_wait<1>(); __syncthreads();
  mma(S, Q_reg, Ks[j % 2]);              // QKᵀ
  online_softmax_update(S, m, l, O);     // 行内 4 线程合作：shfl 做 rowmax/rowsum
  mma(O, P_reg, Vs[j % 2]);              // PV
}
```

三个关键点：

1. **`cp.async` 双缓冲**：搬运和计算重叠，消灭"load 完才算"的空泡。
2. **行内 4 线程合作**：`d = 128 / 32 元素每线程`，rowmax/rowsum 用 `__shfl_xor_sync` 在 4 个 lane 间做，**不需要 shared 和 `__syncthreads`**。这是 FA2 相对 FA1 的重要改进（FA1 用 smem 做规约）。
3. **O 的 rescale 要省**：只有当 `m` 真的变了才 rescale `O`；`l` 的除法推迟到最后一次做（每步除法就浪费一次 N×d 的乘）。

**收益**：H100 上从"能跑"到"~50% 峰值"。

**为什么还不够**：所有东西还是同步的。`cp.async` 是异步的，但 `__syncthreads()` 把整个 CTA 卡住；MMA 是 warp 级同步指令，发射完必须等结果才能做 softmax。硬件明明支持"发射后不等"，但代码没用上。

---

## 5. Step 4 — FA2 的收尾优化（非矩阵指令削减）

这一步不是新硬件，纯算法/代码：

- **沿 sequence 维并行**，grid = `(M_tiles, heads, batch)`，不做 split-K（split-K 要跨 CTA 规约 O 和 l，成本高于收益，只在 decode 那种 N=1 的场景才用）；
- **不存 P 到 smem**，P 直接从寄存器喂给第二个 MMA（前提是 MMA 支持寄存器操作数）；
- **`l` 只在最后除**，中间只累加；
- **`exp` 用 `__expf`/`ex2.approx`** 而不是 `expf`（精度够，快一个数量级）；
- **避免 `m`、`l`、`O` 三个状态各自多次读写**：把它们全放寄存器，per-thread 只有 32 个元素。

**收益**：FA2 在 A100 上约 2× FA1；H100 上仍然只能到 ~35–40%，因为同步问题没解决。

---

## 6. Step 5 — Hopper：把"异步"真正用起来（FA3）

Hopper 给了三件套，缺一不可：

| 原语 | 作用 | 替代了 |
|---|---|---|
| **TMA**（`cp.async.bulk.tensor`） | 单指令发起 HBM↔smem 大块异步拷贝，地址/边界由 descriptor 处理 | 手写 index + `cp.async` |
| **WGMMA**（`wgmma.mma_async`） | warp-group（128 线程）级异步 matmul，**操作数直接从 smem 读**，不占寄存器 | warp 级 `mma`（同步、操作数进寄存器） |
| **`setmaxnreg`** | warp-group 级寄存器再分配：让 DMA warp 让出寄存器给数学 warp | 静态平均分配（warp 之间不能不同） |
| **named barrier** | 只让部分线程在某 barrier 上同步 | `__syncthreads()`（全 block） |

**Warp specialization**：把 CTA 拆成角色，每个 warp 只做一件事：

```
block = 288 线程 = 1 个 producer warp(32) + 2 个 consumer warpgroup(128 × 2)
  producer : 只发 TMA load（K、V → 环形 smem buffer）
  consumer : 只发 WGMMA 和 softmax
```

（这个 288 的划分在多个开源实现里一致，比如 [NSL 的 Hopper PTX 模板](https://github.com/bwiemz/NSL/blob/main/crates/nsl-runtime/src/cuda/kernels_hopper.rs)：`Block: (288,1,1) -- 1 producer warp + 2 consumer warpgroups`。）

**Ping-pong 调度**（FA3 的招牌）：两个 consumer warpgroup 交替，A 算 MMA 时 B 算 softmax，反之亦然。关键是**用 `setmaxnreg` 把寄存器额度在这些 warpgroup 之间来回倒**，让正在算 softmax 的那个拿到足够寄存器。这样 MMA 单元和 SFU 就同时在忙。

**效果**：H100 上 1.6–3× 加速，BF16 至多 **85% 利用率**，FP8 达 **1.3 PFLOPS**（[NeurIPS 2024 slides](https://neurips.cc/media/neurips-2024/Slides/93328.pdf)）。

**为什么还不够（到了 Blackwell）**：WGMMA 在 Blackwell 上**没有前向兼容**，必须换 `tcgen05`；而且硬件比例变了（见下节）。

---

## 7. Step 6 — FP8（Hopper 上的低精度）

两件事，缺一个精度就废：

1. **Layout conformance**：wgmma 的 FP8 操作数有特定的寄存器/共享布局要求（K 方向必须成对交错），必须按这个布局来打包 Q/K/V，不能随便转置。
2. **Incoherent processing**：FP8 的 E4M3 只有 ~448 的动态范围，而 Q/K 里有离群通道。做法是给 Q 乘一个**随机正交（或 Hadamard）矩阵**，把离群值摊到所有通道上，再做 per-row scale；输出前把反变换合并进 `O` 的 epilogue（因为正交变换可结合进 PV）。这样不加 smoothing 开销就保住了精度。

**效果**：H100 FP8 注意力 ~1.3 PFLOPS，是 BF16 的 1.3× 左右（不是 2×——因为 softmax 部分还是 FP32）。

---

## 8. Step 7 — Blackwell：FA4（瓶颈已经不是矩阵乘了）

先看物理事实：

| 资源 | H100 | B200 | 变化 |
|---|---|---|---|
| BF16 tensor core | 4096 ops/clk/SM | **8192** | ×2 |
| MUFU（exp） | 16 ops/clk/SM | **16** | 不变 |
| smem 读带宽 | 128 B/clk/SM | **128** | 不变 |

roofline（M×N tile，head dim d）：

```
T_MMA  = 4MNd / 8192
T_smem = 3MNd / 8192      ← 因为一个 128×N 的 MMA 要把 smem 操作数读多遍
T_exp  = MN / 16
```

| tile | MMA | smem | exp |
|---|---|---|---|
| 128³ | 1024 | 768 | 1024 |
| 256×128² | 2048 | **1536** | **2048** |

结论：**非矩阵单元占了 25–60% 的执行时间**。FA4 的五个手法全部对准这一点：

1. **全异步 MMA + TMEM**：Blackwell 的 MMA 直接写 TMEM（256 KB/SM），不占寄存器，所以敢用 **128×128** 的累加器（Hopper 是 64×128），也才能把 P 通过 TMEM 而不是寄存器堆传给第二个 MMA。
2. **软件模拟 exp**：`2^x = 2^⌊x⌋ · 2^{x-⌊x⌋}`，整数部分用 IEEE754 指数域的位操作拼（移位+加），小数部分用 3 次多项式（Cody-Waite range reduction + Horner/FMA）。**只模拟 10–25% 的元素**，其余走 `MUFU.EX2`——全模拟会因寄存器压力反噬。精度：3 次多项式 fp32 最大相对误差 8.8e-5，但舍入到 BF16 后 99% 的输入与硬件差 ≤ 1 ULP（BF16 量化误差 3.9e-3 远大于它）。
3. **条件 rescale**：`m` 没变就跳过整块 `O` 的 rescale —— 报道称可省掉 **~90%** 的 softmax rescale。
4. **拆出 "correction" warpgroup**：因为 P 走 TMEM，`O` 的 rescale 可以从 softmax 关键路径摘出去，交给第四个 warpgroup。
5. **2-CTA MMA**：一对 CTA 协作执行一个 MMA，各自只 stage **一半的 B**（N 方向切分），**smem 流量直接减半**；backward 里据此重构 dQ，把原子加次数减半，并提供**确定性模式**（几乎无额外开销，RL 训练要可复现）。

外加**调度**：causal mask 下标准网格是从短到长刷 tile，SM 尾部利用率差。FA4 用 **LPT（longest processing time first）**：batch 放最外层、head 做 swizzle（避免把所有 head 的 KV 一次性拉进来冲掉 L2），让长块先跑。

**实测**：B200 上 BF16 **1613 TFLOPS = 71% 理论峰值**，比 cuDNN 9.13 快 1.3×、比 Triton 快 2.7×。实现**全部用 CuTe DSL（Python 内嵌）**，编译时间比 C++ 模板快 20–30×（[论文](https://ar5iv.labs.arxiv.org/html/2603.05451)）。

**FlexAttention 实测**（GB200，[PyTorch 博客](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/)）：forward 比 Triton 快 **1.6–3.2×**，backward 快 **1.85–2.3×**；backward 已追平甚至超过 cuDNN，forward 对 cuDNN 还有差距，**causal 比 noop 差得更多**——因为 block-sparse 迭代的调度开销盖过了 FA4 内置 causal 路径的优势。

---

## 9. Step 8 — 工程现状（2026-12，别踩坑）

- 代码在 `Dao-AILab/flash-attention` 的 `flash_attn/cute`，发布走**独立 tag**：最新是 `fa4-v4.0.0.beta42`（2026-12-01），**仍是 beta**。近期的修的都是工程细节：CuTe DSL 4.7–4.9 的废弃 API、SM90 + 非 128 KV tile 的 varlen block-sparse、hdim 256 的 backward、paged KV 的 CUDA graph capture。
- **backend 默认值是有分层的**：SGLang 把 SM100 的多模态 attention 默认从 `triton_attn` 改成 `fa4`，**SM90 仍默认 fa3**，而 **SM120（RTX 5090）继续用 triton_attn，因为 FA4 的 CuTe kernel 在 SM120 上编译有问题**（[PR #21595](https://github.com/sgl-project/sglang/pull/21595)）。
- 收益是分场景的：同一个 PR 里，低并发下 TTFT 降 10.5%、P99 降 16.6%，但 **TPOT 基本不变（6.81 → 6.84 ms）**——decode 阶段的 attention 本来就小，换 kernel 不动瓶颈。

---

## 10. 自己写的话，路线怎么排

| 阶段 | 做什么 | 达到什么 |
|---|---|---|
| 1 | FA2 结构 + `cp.async` 双缓冲（SM80） | 正确 + 50% 峰值 |
| 2 | 换 wgmma + TMA（SM90） | 70–80% |
| 3 | warp specialization + ping-pong + `setmaxnreg` | 85% |
| 4 | FP8（layout conformance + incoherent） | 1.3 PFLOPS 级 |
| 5 | 才轮到 tcgen05/TMEM/2-CTA（SM100）与 exp 模拟 | 71% of B200 |

> ⚠️ 不要一上来抄 FA4 的多 warpgroup 流水。它是为"MMA 比 softmax 快 2 倍"这个**特定失衡**设计的；在 SM80 上没有 TMEM、没有 2-CTA，这套复杂度只会让你更慢。

---

## 11. 验证清单

正确性：
- [ ] 与 Step 0 的 fp32 参考比 `max_abs_err`（BF16 通常 ≤ 1e-2，FP8 用 cos-sim ≥ 0.999）
- [ ] N 非 2 的幂、causal、GQA（Q 头数 ≠ KV 头数）、varlen（变长 batch）
- [ ] 因果 mask 的边界（`j == i` 那一格）
- [ ] 确定性：同一输入两次跑是否 bit-exact（FA4 有 deterministic 模式）

性能：
- [ ] `dram__bytes` 应 ≈ O(Nd)，与 N² 无关（这是 FA 的定义性指标）
- [ ] `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak` 应 > 60%
- [ ] 分别测 prefill（N 大）与 decode（N=1），两者最优 kernel 不同
- [ ] softmax 的 `MUFU` 占用（`sm__inst_executed_pipe_xu`）——这个高就是 FA4 那种瓶颈

常见错误：
1. `m`/`l` 用 fp16 存 → 长序列溢出或精度崩；
2. rescale 时用旧 `m` 而不是先更新 `m'`；
3. 最后忘了 `O /= l`，或者 `l` 的初始值设成 0 而 `m` 是 -inf（`exp(-inf - -inf) = NaN`，要特判）；
4. `cp.async` 的双缓冲索引和 `__syncthreads` 顺序错，导致读到半新半旧的 K；
5. 只测了美颜过的 N（如 4096），在 N=127 这种尾块上崩。

---

## 参考

- FA4 论文（arXiv 2603.05451，roofline 推导、exp 模拟精度表、2-CTA、LPT）：https://ar5iv.labs.arxiv.org/html/2603.05451
- PyTorch 博客，FlexAttention + FA4（实测 1.6–3.2×、causal 差距）：https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/
- FlashAttention-3 NeurIPS 2024 slides（1.6–3×、85%、1.3 PFLOPS FP8）：https://neurips.cc/media/neurips-2024/Slides/93328.pdf
- FA3 论文（warp-specialization + pingpong 的正式描述）：https://proceedings.neurips.cc/paper_files/paper/2024/file/7ede97c3e082c6df10a8d6103a2eebd2-Paper-Conference.pdf
- `fa4-v4.0.0.beta42` 发布说明（2026-12-01，仍是 beta）：https://newreleases.io/project/github/Dao-AILab/flash-attention/release/fa4-v4.0.0.beta42
- SGLang PR #21595（SM100 默认 fa4、SM90 仍 fa3、SM120 编译问题、实测 TTFT/TPOT）：https://github.com/sgl-project/sglang/pull/21595
- Hopper PTX 模板实现（288 线程 = 1 producer + 2 consumer 的具体划分）：https://github.com/bwiemz/NSL/blob/main/crates/nsl-runtime/src/cuda/kernels_hopper.rs
- FA3 异步原语的中文拆解（TMA / WGMMA / setmaxnreg / named barrier）：https://github.com/llm-infra-atlas/llm-infra-atlas.github.io/blob/main/docs/attention/fa/03_fa3_hopper_async.md
- 机器之心报道（"避免 90% 的 softmax rescaling" 的数字出处、2-CTA 共享操作数的通俗版）：https://eu.36kr.com/en/p/3711195049046148
