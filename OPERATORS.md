# 五个算子的原理与当前最优实现（调研笔记）

调研时间：2026-12-14。目标硬件按 NVIDIA datacenter（SM80/89/90/100）讨论，标注了各手法首次出现的架构。
每条结论后面括号里是来源编号，见文末。

先给一个总览，后面逐条展开。

> **逐算子实现路线**（从朴素到最优的 step-by-step 教程，各放在对应目录下）：
> [`AddRMSNorm/README.md`](AddRMSNorm/README.md) ·
> [`FlashAttention/README.md`](FlashAttention/README.md) ·
> [`QKNormRoPE/README.md`](QKNormRoPE/README.md) ·
> [`SiluAndMul/README.md`](SiluAndMul/README.md) ·
> [`w8a8_block_fp8_matmul/README.md`](w8a8_block_fp8_matmul/README.md)

| 算子 | 性质 | 瓶颈 | 当前最优形态 |
|---|---|---|---|
| AddRMSNorm | 纯 memory-bound | HBM 带宽 + launch 开销 | 单 kernel 原地改写 residual/input，再往前后各吞一个算子（all-reduce / FP8 量化） |
| FlashAttention | compute-bound（Blackwell 上转向 smem/SFU 受限） | 三级：MMA / smem 带宽 / exp 单元 | FA4（CuTe DSL，B200，1613 TFLOPS，71% 利用率） |
| QKNormRoPE | memory-bound + 小 kernel launch | launch 开销、Q/K 往返 HBM | 一个 warp 一个 head，load→warp reduce→rotate→直接写 KV cache |
| silu_and_mul | 纯 memory-bound | 带宽，且被向量化宽度卡住 | 1 CTA/行 + 128/256-bit 向量化，向上游 GEMM epilogue 或下游 FP8 量化融合 |
| w8a8 FP8 GEMM | compute-bound | tensor core 利用率 + 反量化开销 | DeepGEMM（SM90 1D2D / SM100 UMMA+TMEM），或 CUTLASS block-scaled（MXFP8/NVFP4） |

---

## 1. AddRMSNorm

### 1.1 数学

```
h_t = h_{t-1} + x_t                      # 残差（pre-norm 结构里 h 要留到下一层）
y   = h_t * rsqrt(mean(h_t^2) + eps) * g  # g 是 per-channel 的 gain
```

注意两个输出：**h_t 必须写回**（下一层还要用），**y 是 norm 后的结果**。所以这个算子的函数签名天然是"双输入双输出、原地改写"：

```cuda
fused_add_rms_norm(input /*x，输出 y 写回这里*/, residual /*h，原地更新*/, weight, eps)
```

vLLM 就是这么定的 `[6]`。很多人第一次写会漏掉 h_t 要写回，或者多分配一个 buffer，融合的收益立刻消失。

### 1.2 为什么不融合就亏

设 hidden = H，元素 2 字节。拆开做：

- add kernel：读 x(H) + 读 h(H) + 写 h(H) = 3H
- norm kernel：读 h(H) + 写 y(H) = 2H
- 合计 5H，两次 launch

融合后：读 x(H) + 读 h(H) + 写 h(H) + 写 y(H) = 4H，一次 launch。**省 20% 流量**，外加一次 launch（小 batch 下 launch 本身就是主要成本）。

### 1.3 最优实现的关键手法

1. **一行一个 CTA**，`grid = num_tokens`。行内所有线程协作。
2. **两趟循环 + CTA 级规约**。第一趟：`temp = x + h; variance += Σtemp²; h = temp`（顺手写回）；第二趟：`y = h * rsqrt(var/H+eps) * g`。第二趟重新读 h，但 h 刚被这个 CTA 写过，命中 L1/L2，代价可接受。vLLM 的 `fused_add_rms_norm_kernel` 就是这个结构 `[6]`。
   - 如果 H 小到能整行驻留寄存器（H ≤ 4096 用 1024 线程 × 4 元素），可以一趟搞定、完全不重读，FlashInfer 的 fixed-width 变体走这条路 `[10]`。
3. **向量化**：bf16/fp16 用 128-bit（8 元素）packed load/store，vLLM 要求 `hidden % 8 == 0` 且指针 16B 对齐，否则掉到标量路径 —— 这就是为什么"融合了反而更慢"经常是对齐没满足 `[6]`。
4. **block size 要随 num_tokens 变**：`num_tokens < 256` 用 1024 线程，否则降到 256，让更多 CTA 上 SM 做延迟隐藏（memory-latency bound）`[6]`。
5. **数值**：Σx² 和 v 都用 fp32 累加，`rsqrtf(var/H + eps)`。eps 的位置（在 mean 里还是外）和 Gemma 的 `(1+g)` 变体不一样，抄实现时先对一遍 PyTorch 参考。
6. **确定性**：block size 依赖 num_tokens 会让不同 batch 的规约顺序不同、结果不 bit-exact。vLLM 的 batch-invariant 模式把 block 锁死 1024 就是这个原因 `[6]`。要做 RL / 可复现实验必须注意。

### 1.4 往前后再吞一层（这才是真正的收益来源）

- **向上融合 all-reduce**（TP）：`fuse_allreduce_rms`，把 all-reduce 的规约和 norm 的规约合到同一个同步点上 `[5]`。
- **向下融合 FP8 量化**：`fused_add_rmsnorm_quant` = add + RMSNorm + 1×128 block FP8 量化，一趟做完 `[5][10]`。这样 GEMM 直接吃 fp8，省掉一次 bf16 读 + 一次 fp8 写。
- **研究向**：FlashNorm 用数学等价变换把 RMSNorm 折进相邻线性层 `[15]`。我没细读推导，别当结论用。

### 1.5 实现清单

- [ ] 输入输出指针别名关系写清楚（input/residual 原地改写）
- [ ] 128-bit 向量化 + 标量 fallback
- [ ] fp32 累加 + `__syncthreads` 前后两次屏障
- [ ] cubic/block 尺寸随 token 数分支
- [ ] 可选：量化 epilogue

---

## 2. FlashAttention

### 2.1 算法

分块 + online softmax：Q 的 tile（M×d）常驻，沿 K/V 方向迭代，维护 running max `m`、running 分母 `l`、以及被 rescale 的累加器 `O`。每来一块 K：

```
S = Q Kᵀ            (MMA)
m_new = max(m, rowmax(S))
P = exp(S - m_new)
l = l * exp(m - m_new) + rowsum(P)
O = O * exp(m - m_new) + P V      (MMA)
```

最后 `O /= l`。核心价值：**N×N 的 S/P 从不落 HBM**，只活在片上。

### 2.2 三代的分界线

- **FA2**：沿 sequence 维并行（grid = M_blocks × heads × batch），把 FA1 的 split-K 去掉，减少 non-matmul 工作。
- **FA3（Hopper）** `[4]`：利用 Hopper 的两个新指令 —— **WGMMA**（异步、操作数直接从 smem 取，不占寄存器）和 **TMA**（gmem↔smem 的批量搬运，省寄存器、省地址计算）。两个层次的 overlap：
  - warp-specialization：warp 分成 producer（TMA）/ MMA / softmax 角色，只做一件事；
  - ping-pong：两个 consumer warpgroup 交替，A 做 MMA 时 B 做 softmax，把 softmax 的延迟藏进 MMA 的时隙里。
  - FP8 支持靠两招：**layout conformance**（让 fp8 操作数满足 wgmma 的排布要求）+ **incoherent processing**（Q 乘一个随机正交/Hadamard 矩阵把离群值摊平，再逐行 scale，反变换合并进输出）。
- **FA4（Blackwell）** `[1]`：不是简单移植——Hopper 的 wgmma 在 Blackwell 上没有前向兼容，必须换 tcgen05。FA4 的出发点是"非对称扩展"：

| 资源 | H100 | B200 | 变化 |
|---|---|---|---|
| BF16 tensor core | 4096 ops/clk/SM | 8192 | ×2 |
| 指数单元 MUFU | 16 ops/clk/SM | 16 | 不变 |
| smem 带宽 | 128 B/clk/SM | 128 | 不变 |

roofline 一算就发现：`T_MMA = 4MNd/8192`，`T_smem = 3MNd/8192`，`T_exp = MN/16`。在 256×128² 的 tile 下 smem 1536 cycles、MMA 2048、exp 2048 —— **非矩阵单元反过来成了瓶颈，占比 25–60%** `[1]`。

FA4 的五个手法（这是目前最值得学的一份设计）：

1. **全异步 MMA + TMEM**：Blackwell MMA 直接写 TMEM（256KB/SM），不再占寄存器，于是敢用 128×128 的累加器（Hopper 是 64×128）。P 通过 TMEM 传递而不是寄存器堆。
2. **软件模拟 exp**：`2^x = 2^⌊x⌋ · 2^{x-⌊x⌋}`，整数部分用 IEEE754 指数域位操作拼，小数部分用 3 次多项式（Cody-Waite range reduction + Horner/FMA）。**只模拟 10–25% 的元素**（其余仍走 MUFU.EX2），因为全模拟会撑爆寄存器反而溢出。精度：3 次多项式 fp32 最大相对误差 8.8e-5，但舍入到 BF16 后与硬件几乎不可分（99% 的输入差 ≤1 ULP）`[1]`。
3. **条件 rescale**：max 没变就跳过整块 O 的 rescale（省 FMA 和寄存器带宽）。
4. **拆出"校正" warpgroup**：因为 P 走 TMEM，O 的 rescale 可以从 softmax 关键路径上摘出去，交给专门的 warpgroup。
5. **2-CTA MMA**：一对 CTA 协作执行一个 MMA，各自只 stage 一半的 B，**smem 流量减半**；顺带把 backward 的 dQ 重构成原子加次数减半。还有"确定性模式"，几乎无额外开销，给 RL 训练用（可复现）。

外加调度：causal mask 下用 **LPT（longest processing time first）** 排 tile —— batch 放最外层、head 做 swizzle，既让长 causal 块先跑满 SM，又不会把 L2 里的 KV 冲掉 `[1]`。

### 2.3 实测数字（写论文/汇报可以直接引）

- FA3：H100 上 BF16 1.6–3× 加速，至多 85% 利用率，FP8 达 1.3 PFLOPS `[4]`。
- FA4：B200 BF16 最高 **1613 TFLOPS/s = 71% 理论峰值**，比 cuDNN 9.13 快 1.3×、比 Triton 快 2.7× `[1]`。
- 实现语言：FA4 完全用 **CuTe DSL（Python 内嵌）** 写，编译时间比 C++ 模板快 20–30× `[1]`；PyTorch 的 FlexAttention 已接 FA4 backend `[2]`。代码在 `Dao-AILab/flash-attention` 的 `flash_attn/cute` 目录。

### 2.4 自己写的话，路线怎么排

1. FA2 结构 + `cp.async`（SM80）跑通正确性；
2. 换 wgmma（SM90）或 tcgen05（SM100）+ TMA；
3. 加 warp specialization + ping-pong；
4. 最后才碰 fp8（layout conformance + 离群值处理）。

别一上来就学 FA4 的多 warpgroup 流水——它是为"MMA 快到 softmax 跟不上"这个特定失衡设计的，在 SM80 上纯属浪费复杂度。

---

## 3. QKNormRoPE

### 3.1 数学

对每个 head 的向量（长度 = head_dim，通常 128）：

```
q_h' = q_h * rsqrt(mean(q_h^2) + eps) * γ_q      # QK-Norm（per-head RMSNorm）
k_h' = k_h * rsqrt(mean(k_h^2) + eps) * γ_k
(q'_{2i},  q'_{2i+1})  ← 旋转 θ_i 角                # RoPE，NeoX/half-split 布局
```

Qwen3 / Qwen3-Next / Gemma 系列都有 QK-Norm（Qwen2 没有），所以这个融合是模型驱动的。

### 3.2 为什么能融、为什么要融

**能融的数学前提**：norm 需要 head 整行（128 个元素）做规约，RoPE 只需要同一行内的成对元素。**同一份数据、同一次驻留寄存器**，天然一个 kernel 干完。

**要融的工程理由**：

- 拆开是 3 次 launch（RMSNorm(Q)、RMSNorm(K)、RoPE(Q,K)），Q/K 各在 HBM 往返 3 次；
- head 只有 128 元素 = 256 字节，是典型的**小行**问题：每个 kernel 都在搬很少的数据，launch 和调度占比极高；
- QKV 的物理布局（`[T, 3H]` 或 `[T, H, 3d]` 打包）和 attention 要的布局（head-major）不一致，拆分做就多一次 reshape/copy —— **这是"plus-QK"里那个"布局变换"真正的含义**。融合版在算完直接写到目标布局，K 甚至直接写进 **paged KV cache**。

### 3.3 最优实现的形状（SGLang / vLLM 是两个独立实现，结论一致）

SGLang PR #43425 的 `FusedQKNormRoPEWithCache<kUsePDL, CacheT>` `[8]`：

1. **一个 warp 一个 head**。128 / 32 = 每 lane 4 个元素，一次 64-bit 向量 load。
2. `warpReduceSum` 用 5 步 `__shfl_xor_sync`，没有 smem、没有 block 屏障 —— 这是"每 head ≤128 维"才成立的前提。
3. `rsqrt(var/128 + eps)`，乘 γ，紧跟 rotate。
4. RoPE 的 cos/sin 从 **cos_sin_cache** 取（预计算，2 float per pair），**旋转算术跟随 cache 的 dtype**，这样和拆分版逐位对齐（PR 明确把"匹配拆分路径"当验收标准）。
5. **直接写 KV cache**（模板参数 `CacheT`），省掉"先写连续 buffer 再 scatter 进 cache"。
6. **kUsePDL**：programmatic dependent launch，让这个 kernel 和上一个 kernel 的尾部重叠启动，吃掉小 batch 下的启动空泡。

vLLM 侧的对应物是 `enable_qk_norm_rope_fusion` 编译期 pass，kernel 从 TensorRT-LLM 移植 `[5][9]`。

### 3.4 三个必须知道的现实

- **收益没那么神**。vLLM 官方文档给的端到端增益是 **2–3%，且默认关闭**，只在低 num_tokens 生效 `[5][18]`。原因是：prefill 大 batch 时这些 kernel 本就只占几个百分点；它还会挡住 Inductor 自己的融合。你图里"14–15×"是**小 batch 下 kernel 自身的加速**（launch 开销占比接近 100% 时完全可能），"3×"是消除中间往返后的 kernel 级增益 —— 两者都不是端到端数字。汇报时别混用。
- **只支持 FP16/BF16**（SM80/89/90/100），ROCm 上这个 pass 不可用 `[5][18]`。
- 条件：head_dim ≤ 128 才能一个 warp 搞定；超过就要两段式（warp 内 + smem）。

### 3.5 实现清单

- [ ] 布局：Q/K 是 `[T, H, d]` 还是 `[T, 3H]`？后者要先做 head 切片
- [ ] 规约精度 fp32，`shfl_xor` 5 步
- [ ] RoPE 是 NeoX(half-split) 还是 GPT-J(interleaved)？**两者成对顺序完全不同，混了就静默错误**
- [ ] cos/sin cache 的 dtype 与旋转算术的 dtype 一致
- [ ] 边界：GQA 下 K/V 的 head 数少于 Q，KV cache 写入的 index 映射
- [ ] 和拆分版做 bit-exact 对拍

---

## 4. silu_and_mul

### 4.1 数学与布局

```
out[i] = silu(gate[i]) * up[i],   silu(x) = x·σ(x) = x / (1 + e^{-x})
```

输入 `[..., 2d]`，默认**前一半是 gate、后一半是 up**（vLLM `silu_and_mul`）；有的模型反过来（`mul_and_silu`），还有 interleaved 排布（`swigluoai_and_mul`，`[gate0, up0, gate1, up1, ...]`）`[7]`。**第一件事是确认哪一种**，这是最容易静默错的地方。

### 4.2 瓶颈：纯带宽

每行读 2d、写 d，计算量不到 1 FLOP/元素。所以唯一有意义的目标函数是**有效带宽**，roofline 就是 `3d×2 bytes / HBM_BW`。

### 4.3 最优实现的手法（vLLM `act_and_mul_kernel` 是很好的范本）`[7]`

1. **grid = num_tokens，一行一个 CTA**，`block = min(d/vec, 1024)`。一行内的 gate/up 两段地址是 `ptr` 和 `ptr + d`，天然连续，不需要 2D 索引。
2. **向量化宽度是核心**：SM80/90 用 128-bit（8×bf16）`ld128/st128`；**SM100 + CUDA ≥ 12.9 且 num_tokens > 128 时切 256-bit `ld256/st256`**。更宽的单指令访问减少指令数、也让 L2 sector 用满。要求 `d % vec_size == 0`，否则掉标量路径（vLLM 后来还补了指针对齐检查以修 misaligned 崩溃）。
3. **packed fp16x2 计算**：`cast_to_float2` 把 2 个元素一起送进 exp，减少指令数。
4. **窄回输入 dtype 再相乘**：`(T)(silu(gate)) * up`，注意乘法发生在**输入精度**上而不是 fp32 —— vLLM 特意如此以便和 PyTorch 参考 `F.silu(x[..., :d]) * x[..., d:]` 逐位一致，并有测试钉住 `[7]`。想追峰值可以放宽到 fp32 乘，但就对不上 PyTorch 了。
5. **变体都在同一个模板里**：`alpha`（clamp 用）、`beta`、`limit`（Qwen 的 `silu_and_mul_clamp`）、`act_first`；MoE 走 `masked_moe_activation`（只处理 valid token，跳过 padded 行）。

### 4.4 真正的加速来自"别落地"

单看它自己是带宽下限，再怎么优化也就那样。收益在两侧：

- **上游**：把激活融进 GEMM 的 epilogue —— up/gate 投影的 tile 算完还在 smem 里，直接算 `silu*up` 再写 fp8/bf16，**整个 2d 中间张量的写+读被消掉**（理论上省 3d 的流量，接近 2×）。代价：GEMM 的 CTA tile 必须同时覆盖 gate 和 up 两半，对 tile 划分有硬要求，不是改个 epilogue 就行。
- **下游**：融合 FP8 block 量化 `fuse_act_quant` / `activation + 1×128 quant` `[5][10]`，输出直接是 fp8 + per-128 scale，喂给 §5 的 GEMM。vLLM 的 `situ_and_mul_quant` 已经是 4 级流水（`NUM_STAGES=4`）+ `__launch_bounds__` 的形态 `[7]`。

### 4.5 实现清单

- [ ] gate/up 顺序 + 是否 interleaved
- [ ] 128-bit（必须）/ 256-bit（SM100 加分）
- [ ] 对齐 fallback
- [ ] 和 PyTorch 的 bit-exact 对拍（乘法精度位置）
- [ ] 可选 clamp / alpha 变体
- [ ] 可选：融合 FP8 量化输出

---

## 5. w8a8-fp8-quant-gemm

### 5.1 是什么、为什么

A（激活）和 B（权重）都量化到 **FP8**（E4M3 为主，E5M2 用于梯度），累加器 fp32，output 再反量化。

- **性能**：FP8 tensor core 是 BF16 的 **2×**（per SM，Hopper 和 Blackwell 都是），HBM 流量减半；
- **精度**：FP8 E4M3 只覆盖 ~±448，而 LLM 的激活有大量离群值，**per-tensor scale 会把非离群部分压进 denormal/0**，精度崩掉。所以全部工程难点都在 scale 的粒度上。

### 5.2 scale 粒度阶梯（这是这个算子的核心知识）

| 粒度 | scale 形状（A[M,K]） | 成本 | 用途 |
|---|---|---|---|
| per-tensor | 1 | 最便宜 | 静态校准，精度最差 |
| per-token | [M] | 每行一次 amax 规约（运行时 = dynamic） | 激活的标准做法 |
| per-token-per-128-ch | [M, K/128] | 每 128 个一组 | **DeepSeek-V3 配方** `[17]` |
| per-128x128-block | [N/128, K/128] | 权重侧 | 同上（权重静态，离线算） |
| MXFP8 / NVFP4（硬件） | 32 / 16 元素一组，E8M0 或 E4M3 scale | MMA 内建，**无显式反量化** | Blackwell 原生，精度最好 |

前四行都要软件处理 scale，最后一行由 `tcgen05.mma.block_scale` 硬件完成 `[13]`。

### 5.3 软件 block scale 的致命细节：K 方向不能"先算完再乘"

一个大的 `A@B` 里，K 方向每 128 个元素就换一次 `scale_a × scale_b`，所以**不能**矩阵乘完再一次乘总 scale。DeepGEMM 的做法是**分段提升**：每跑完一个 128-K 的 WGMMA 段，就把这段的部分累加乘上 `scale_a_block × scale_b_block`，加到 fp32 累加器里 `[17]`：

```
acc_f32 += (partial_fp32_of_128K) * (sa[k/128] * sb[n/128][k/128])
```

为了摊薄这些 FFMA，DeepGEMM 每 4 个 WGMMA 步（K=512）才提升一次，scale 提前 load 进寄存器。这就是 `fp8_gemm_1d2d` 与 `1d1d` 的本质区别：**1D1D 两端都是 1-D tile scale（简单），1D2D 是激活 1-D + 权重 2-D block scale（V3 配方）** `[17]`。

### 5.4 架构差异

- **SM89 (Ada)**：没有 wgmma/tcgen05，用 `mma.sync`，通常只做 per-tensor 或 per-channel，靠 CUTLASS 的 FastAccum 之类技巧。
- **SM90 (Hopper)**：wgmma（异步、smem 操作数）+ TMA + warp-specialized persistent kernel；生产者 warp 做 TMA + scale 加载，数学 warp 只发 MMA，epilogue warp 做反量化和 cast。DeepGEMM 的 H800 记录是 **1550 TFLOPS** `[17]`。
- **SM100 (Blackwell)**：`tcgen05` / UMMA，累加器在 **TMEM**（不占寄存器），**2-SM（2-CTA）MMA + multicast**（一份 B 给两个 SM 用，省 smem 和带宽），**UTCCP** 做片上转置，原生 block-scaled MMA。DeepGEMM 在 2026 年初已转为 **SM100-only**，支持 FP8/FP4，SM120 在移植中 `[11][12]`。
- **SM120 / 消费级**：cuDNN "Frost" 模板通过 cuDNN 后端暴露 MXFP8/NVFP4 grouped GEMM（FlashInfer 已接）`[16]`。

### 5.5 库选型（2026-12 现状）

- **DeepGEMM**：JIT（Python 模板生成 CUDA），只为 DeepSeek 真实形状优化，拒绝做 CUTLASS 替代；grouped GEMM（MoE）是强项 `[11][12]`。
- **CUTLASS 4.x**：block-scaled GEMM 走 Operator API，`Sm100 + KernelScheduleAuto` 自动选 tcgen05 collective；MXFP8 / NVFP4 / MXFP8×MXFP4 都支持 `[13][16]`。
- **FlashInfer**：封装 DeepGEMM 与 cuDNN 后端，MoE grouped GEMM `[16]`。
- **vLLM**：三后端并存（DeepGEMM / CUTLASS block / b12x），实测中 DeepGEMM 覆盖不到的层会 fallback，而 fallback 的边界条件极其琐碎（E8M0 scale 要 upcast 到 fp32、N 必须是 128 的倍数才有块 kernel）`[3]`。

### 5.6 实现清单与坑

- [ ] **量化必须上游融合**：否则多一次读 A(bf16) + 写 A(fp8) + 一次 amax 规约，2× 收益直接没了一半（见 §1.4、§4.4）
- [ ] scale 布局：MN-major 还是 K-major，是否转置（`is_scale_transposed`），和 kernel 期望的 swizzle 对齐
- [ ] TMA 要求 stride 16B 对齐；K 最好是 128 的倍数
- [ ] 累加器 fp32 + 分段提升，别在 fp8 里累加
- [ ] epilogue：bias、激活、cast、以及 **N 不为 128 倍数时的 scalar tail**
- [ ] 精度对拍：对同一层分别跑 BF16 与 FP8，看 cos-sim / max-abs-err，不要只看 loss

---

## 一句话总结

前四个（AddRMSNorm、QKNormRoPE、silu_and_mul、以及 §4.4 的融合）都是**memory-bound 的"少搬一次"问题**，收益按流量算，天花板是 HBM 带宽；后一个（FP8 GEMM）是**唯一 compute-bound 且真正的难活**，难点在"细粒度 scale 怎么和 tensor core 的 K 分块对上"。FlashAttention 特殊：它在 Blackwell 上已经从 compute-bound 变成"smem 带宽 + 指数单元"受限，这正是 FA4 存在的理由。

---

## 来源

1. FlashAttention-4 论文（Zadouri et al., arXiv 2603.05451, 2026）：https://ar5iv.labs.arxiv.org/html/2603.05451
2. PyTorch 博客，FlexAttention + FA4：https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/
3. vLLM PR #47988，CUTLASS block FP8 的 E8M0 upcast：https://app.semanticdiff.com/gh/vllm-project/vllm/pull/47988/overview
4. FlashAttention-3 NeurIPS 2024 slides：https://neurips.cc/media/neurips-2024/Slides/93328.pdf
5. vLLM 融合 pass 文档：https://docs.vllm.ai/en/stable/design/fusions/ （中文表格版：https://docs.vllm.tw/en/latest/design/fusions/）
6. vLLM `csrc/layernorm_kernels.cu`：https://raw.githubusercontent.com/vllm-project/vllm/main/csrc/layernorm_kernels.cu
7. vLLM `csrc/activation_kernels.cu`：https://raw.githubusercontent.com/vllm-project/vllm/main/csrc/activation_kernels.cu
8. SGLang PR #43425，Qwen3 QK-Norm+RoPE 融合（SM100）：https://github.com/sgl-project/sglang/pull/43425
9. vLLM PR #55926，QK norm fusion：https://github.com/vllm-project/vllm/pull/55926
10. FlashInfer norm API：https://docs.flashinfer.ai/api/norm.html
11. Blackwell GPU Wiki，DeepGEMM：https://0xsero.github.io/blackwell-gpu-wiki/kernels/deepgemm/
12. DeepGEMM SM100 kernel 文档：https://deepwiki.com/deepseek-ai/DeepGEMM/4.2-sm100-kernel-implementations
13. CUTLASS block-scaled GEMM tutorial：https://docs.nvidia.com/cutlass/4.8.0/media/docs/operators/tutorials/006_block_scaled_gemm.html
14. TensorRT-LLM `rms_norm_fuse_residual`（CUDA Tile）：https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/93cb6518b6d6dbd6095748189e626db731f44545/tensorrt_llm/_torch/cuda_tile_kernels/rms_norm_fuse_residual.py
15. FlashNorm（arXiv 2407.09577）：https://arxiv.org/abs/2407.09577
16. FlashInfer PR #6504，SM120 Frost MoE MXFP8/NVFP4：https://github.com/flashinfer-ai/flashinfer/pull/6504
17. DeepGEMM 源码走读（1D1D/1D2D、1550 TFLOPS）：https://github.com/qfc-network/ai-infra/blob/main/deepseek/open-source-week/deep-gemm/en.md
18. vLLM Qwen3Next（融合 gated split + QK-RMSNorm + 部分 NeoX RoPE）：https://docs.vllm.ai/en/v0.34.0/api/vllm/model_executor/models/qwen3_next/
