# FlashAttention：接口、实现、优化与验证

本 README 集中算子接口、构建、阶段覆盖和历史验证状态；完整逐阶段评分与数据保留于独立的 [benchmark.md](benchmark.md)。阶段编号表示方案探索，不保证性能逐步上升。

## 目录

- [目录结构与入口](#layout)
- [计算契约和数值](#implementation)
- [构建与验证](#构建与验证)
- [优化覆盖](#coverage)
- [历史验证状态](#status)
- [优化原理教程](#tutorial)
- [逐阶段 benchmark](benchmark.md)

<a id="layout"></a>
## 目录结构与入口

- `step*/operator.cu`、`common/`：算子实现与接口；阶段 `ANALYSIS.md` 记录取舍。动态库、目标架构 runner 及其源码保留在实现目录。
- `prepare_*.py`：生成实现源码；`build*.sh`：构建动态库/runner，日志写入测试结果目录。
- [vendor](vendor/)、[来源说明](SOURCE.md)：固定参考源码与许可证。
- [tests/FlashAttention](../tests/FlashAttention/README.md)：验证、计时、Sanitizer、拟合工具、结果与维护归档。测试 ROOT 指向实现目录，RESULTS 指向测试结果；实现不依赖测试模块。

<a id="implementation"></a>
## 计算契约和数值

Q形状[B,H,M,D]，K/V形状[B,Hk,N,D]，H%Hk=0。M是query长度，decode=M1；N是KV长度，可以8192。通用输出FP32；CUTLASS SM80输出原dtype。causal采用bottom-right对齐，qlen/klen可指定每batch长度，全mask行输出0。空M无发射，空N输出0。非幂次tail显式处理。

基础五阶段对独立FP64/FP32参考rtol1e-4/atol1e-5。寄存器P输入MMA时窄化FP16/BF16，验收FP16 rtol.003/atol.0006，BF16 rtol.015/atol.004；重复运行逐位一致。FP8配方按cosine>=.999。软件exp拟合和设备密集采样最大相对误差7.4879e-5，原始拟合参数保留，不用文献数字替代实测。

SM80 CUTLASS特化M>N causal因原始unsigned diagonal限制返回801；自写通用和寄存器P阶段覆盖该形状。shared-only容量不足返回-2。cp.async路径要求源指针/行宽16B对齐；stage3/4 FP32 d256可能超shared，明确拒绝。

## 逐步实现

- step0..4：物化、全KV shared、online、cp.async双缓冲、fast exp/条件rescale。
- step4b：成熟固定SM80 Tensor Core特化作为调优参照。
- step4c/4d：自写PTX m16n8k16 QK和PV，P寄存器直接作为PV A片段；4d再组合双缓冲。P无shared/global物化。
- step5a/b/c：真实SM90 TMA/WGMMA、cooperative、ping-pong/setmaxnreg/named barrier。
- step6：一致双侧Hadamard、逐行QK E4M3及scale、转置V。recipe_native在真正WGMMA分数上应用逐行scales，V全head scale并在输出dequant。Hopper接口逐head同步，教学包装不支持同一metadata的并发调用。
- step7a/e：真实SM100 tcgen05/TMEM/P、correction warpgroup；e在主循环里组合25%软件exp、条件TMEM rescale、persistent LPT和8head swizzle。120组调度双射验证。
- step7c：算法split-K两CTA、稳定确定性merge。
- step7d：原生2SM collective，普通MHA映射C=[K,V,0]、Qlatent=[Q,0,0]。d<=256，128行query填充，causal逐query改变有效N，额外成本明确；真实2SM与split-K不同。
- step8a/b/c：反向原子、成对key减少dQ atomic、固定顺序无原子确定性。
- step8d：两CTA cluster distributed shared合并dQ，SM100a专用，未声称dot循环使用tcgen05。

## 构建与验证

```bash
cd /root/cuda_ops/FlashAttention
source /root/cuda_ops/env.sh
python prepare_register_p_async.py
bash build.sh all
bash build_arch.sh
bash build_blackwell.sh
bash build_two_sm.sh
bash build_integrated_blackwell.sh
bash build_fp8_recipe_native.sh
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validation.py --bench
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_tensor.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_register_p.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_register_p.py --stage step4d_register_p_async
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_edges.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_full8192.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_fp8_recipe.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_partial_exp.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/validate_backward.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/FlashAttention/benchmark_splitk.py
python ../tests/FlashAttention/validate_scheduler.py
bash ../tests/FlashAttention/verify_arch.sh
python ../tests/FlashAttention/document_results.py
```

SM90/SM100专属库必须由CUDA12.9按对应架构编译；verify_arch.sh在4090明确打印未执行，不能据此标记目标硬件正确。step7d packing-sm89.so独立构建命令见其ANALYSIS，普通MHA嵌入数学在4090可验证。

## 实测和推荐

8192×8192、D128、单头causal，BF16中位数：朴素19.567ms；SIMT online33.359ms（负收益）；cp.async11.313ms；fast/conditional11.005ms；CUTLASS Tensor0.599ms；直接全局读取寄存器P8.973ms；寄存器P+双缓冲1.192ms。原始样本和误差保留。5次一般预热/10样本，大8192为3次预热/5样本，事件位于CUDA Graph内。热缓存kernel链计时不代表模型端到端速度。

当前4090对支持的常规形状推荐step4b；需要bottom-right M>N或特殊varlen/输出语义时用已验证自写寄存器/通用路径，显式检查约束。自写4d虽比4c明显快，仍慢于成熟CUTLASS，不将最后阶段自动认作最优。Hopper/Blackwell只报告编译状态，不排名性能。不同shape选择依据完整原始结果，不以论文TFLOPS代替本机。

四项sanitizer覆盖普通、backward、SM80 Tensor、寄存器P双缓冲、FP8布局/旋转、软件exp和2SM打包，均保留日志。ncu硬件计数器被宿主机ERR_NVGPUCTRPERM限制；不能实测DRAM/MUFU/利用率，因此只列理论机制和实际Event耗时。

## 调研纠正

仅旋转Q不会保持QK。本项目Q/K同正交变换，V不变，输出无需反旋转。教程中“decode N1”应按Q长度理解。所谓90% rescale节省、相对厂商库的倍数与峰值利用率均为外部资料，不作为本项目已证实结论。硬件专属未实机验证和局限性在每阶段明确记载。

<a id="coverage"></a>
## 优化覆盖

状态术语：实机=RTX4090 SM89实际执行并保留结果；编译=生成目标架构机器码，未运行，不代表目标硬件正确性或性能已通过。

| 原始文档项目 | 对应阶段/实现 | 验证证据 |
|---|---|---|
| §1 三kernel，物化S/P | step0_materialized | 72基础记录+8192全输出，实机 |
| §2 全K/V片上驻留 | step1_shared_allkv | 小N实机，超shared容量明确拒绝 |
| §3 online softmax m/l/O | step2_online | FP32状态，causal/GQA/varlen/尾部实机 |
| §4 Q驻留、K/V双缓冲cp.async、4lane shuffle | step3_async_double | 实机；16B源对齐与shared opt-in |
| §5 fast exp、late divide、conditional rescale、sequence grid | step4_nonmatmul | 实机；负收益记录保留 |
| §5 Tensor Core GEMM→softmax→GEMM | step4b_tensor_mma | CUTLASS41固定特化，20记录+8192；负diagonal causal拒绝 |
| §5 寄存器P直接供第二MMA | step4c_register_p_mma | 原生PTX mma.sync m16n8k16，P不经shared/global，56记录 |
| §4/5 全部FA2手法组合 | step4d_register_p_async | Q寄存器+cp.async双缓冲+寄存器P+FP32状态，56记录+8192 |
| §6 TMA/WGMMA | step5a_hopper_tma | SM90a编译，目标硬件runner带--verify |
| §6 warp specialization/setmaxnreg/named barrier | step5b_hopper_cooperative | SM90a编译，真实collective |
| §6 ping-pong | step5c_hopper_pingpong | SM90a编译 |
| §7 FP8 layout conformance | step6_hopper_fp8/runner、V transpose | SM90a编译；布局转换实机 |
| §7 incoherent processing、per-row scale | step6_hopper_fp8/operator + recipe_native | Q/K两侧一致Hadamard，18配方实机cos≥.999；逐行scale接入真实WGMMA，SM90a编译 |
| §8 tcgen05/TMEM全异步MMA | step7a_blackwell_tmem | SM100a编译，TMEM独立correction warpgroup |
| §8 10–25%软件exp、条件rescale、LPT/head swizzle组合 | step7e_blackwell_integrated | 在真实TMEM softmax/correction/scheduler中修改并SM100a编译；独立数学验证另在step7b |
| §8 软件exp独立比较 | step7b_partial_exp_lpt | 64实机记录，设备最大相对误差7.4879e-5；10/25/100比例完整保留 |
| §8 原生2-CTA MMA | step7d_native_two_sm | 原生2SM MLA collective；普通独立K/V经C=[K,V,0]嵌入，regular-sm100a.so编译；6组嵌入等价实机，原生不运行 |
| 教学比较：双CTA split-K | step7c_twocta_deterministic | 实机确定性merge；明确不同于原生2SM MMA |
| §8 backward减少dQ原子 | step8b_backward_pairkeys | 实机FP64 autograd；相邻key合一次dQ更新 |
| §8 backward真实两CTA合作减少dQ原子 | step8d_cluster_pairkeys | SM100a编译，cluster distributed shared合并再单次dQ atomic；不同于tcgen05 GEMM |
| §8 backward确定性模式 | step8c_backward_deterministic | 实机固定顺序无原子，与FP64 autograd对照且重复逐位一致 |
| 反向基线 | step8a_backward_atomic | 实机，36反向记录含三阶段 |
| §11 FP16/BF16、非幂次、causal边界、GQA、varlen、determinism | validation/validate_edges/register_p/full8192 | 基础360条记录含容量拒绝、寄存器112条、边界70条、8192全输出14条 |
| 硬件DRAM/MUFU/Tensor利用率 | 受宿主机权限限制 | ncu ERR_NVGPUCTRPERM，不伪造计数器；原始Event计时完整保留 |

文档修正：只给Q乘正交矩阵不保持QK，必须Q/K同旋转。这里V不旋转，因此O不需要反变换。另“decode N=1”容易混淆本目录符号：M是query长度，decode是M=1、N可为长KV cache。

全部单卡方法均保留真实实现，包括慢于上一步的online/warp与资源受限路径。代码依赖共享在common/vendor，阶段入口独立。原始教程作为调研背景保留；SOURCE给出NVIDIA4.2.0来源和许可证。

<a id="status"></a>
## 历史验证状态

以下为历史开发主机结果，本次目录整理没有重新构建或运行 GPU 测试；当前源码不能仅凭历史记录视为重新验收。

验收证据：
- 自写基础五阶段各72条记录，含unsupported共享容量；SM80 Tensor20条。
- 寄存器P直接MMA与寄存器P+cp.async双缓冲各56条；70条空/长KV/tail边界；完整8192x8192 D128单头causal两个dtype共14条全输出正确性与计时。
- FP8双侧Hadamard/布局配方18条cos>=.999，辅助变换12条计时；真实逐行scale到WGMMA接口SM90a编译。
- 软件exp/LPT64条，重新拟合设备最大相对误差7.4879e-5；调度head swizzle120组双射验证。
- backward atomic/pairkeys/deterministic36条FP64 autograd；split-K20条独立确定性计时。
- 基础、backward和高级Tensor/寄存器P/FP8/poly/打包三组四项sanitizer全部零错误、零警告。
- Hopper四runner，Blackwell TMEM、组合exp/correction/LPT、native2SM与regular MHA adapter、cluster backward均编译通过。保留编译日志、机器码摘要和目标硬件验证入口 [verify_arch.sh](../tests/FlashAttention/verify_arch.sh)。


<a id="tutorial"></a>
## 优化原理教程

保留原教程的优化思路和外部参考；下文厂商峰值、库版本、收益与阈值属于历史调研背景，不是本项目实测或本次核实的最新状态。理论流量与目标利用率也不代表取得了硬件计数器。实际接口和状态以上文及 benchmark 为准。

### 0. 约定与 roofline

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

### 1. Step 0 — 朴素实现（三个 kernel，S/P 落 HBM）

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

### 2. Step 1 — 分块：不落 S（但只适用于小 N）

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

### 3. Step 2 — online softmax（算法的核心）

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

### 4. Step 3 — 片上流水：Q 常驻 + K/V 双缓冲（SM80 形态）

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

### 5. Step 4 — FA2 的收尾优化（非矩阵指令削减）

这一步不是新硬件，纯算法/代码：

- **沿 sequence 维并行**，grid = `(M_tiles, heads, batch)`，不做 split-K（split-K 要跨 CTA 规约 O 和 l，成本高于收益，只在 decode 等形状上按实测选择；本项目 decode 指 M=1、KV 长度 N 可很大）；
- **不存 P 到 smem**，P 直接从寄存器喂给第二个 MMA（前提是 MMA 支持寄存器操作数）；
- **`l` 只在最后除**，中间只累加；
- **`exp` 用 `__expf`/`ex2.approx`** 而不是 `expf`（精度够，快一个数量级）；
- **避免 `m`、`l`、`O` 三个状态各自多次读写**：把它们全放寄存器，per-thread 只有 32 个元素。

**收益**：FA2 在 A100 上约 2× FA1；H100 上仍然只能到 ~35–40%，因为同步问题没解决。

---

### 6. Step 5 — Hopper：把"异步"真正用起来（FA3）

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

### 7. Step 6 — FP8（Hopper 上的低精度）

两件事，缺一个精度就废：

1. **Layout conformance**：wgmma 的 FP8 操作数有特定的寄存器/共享布局要求（K 方向必须成对交错），必须按这个布局来打包 Q/K/V，不能随便转置。
2. **Incoherent processing**：FP8 的 E4M3 只有 ~448 的动态范围，而 Q/K 里有离群通道。本项目对 Q 和 K 同时施加相同正交（Hadamard）变换，以保持 QKᵀ；V 不旋转，输出无需反变换。随后分别量化 Q/K；精度通过原始配方记录检查。

**效果**：H100 FP8 注意力 ~1.3 PFLOPS，是 BF16 的 1.3× 左右（不是 2×——因为 softmax 部分还是 FP32）。

---

### 8. Step 7 — Blackwell：FA4（瓶颈已经不是矩阵乘了）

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

### 9. Step 8 — 工程现状（2026-12，别踩坑）

- 代码在 `Dao-AILab/flash-attention` 的 `flash_attn/cute`，发布走**独立 tag**：最新是 `fa4-v4.0.0.beta42`（2026-12-01），**仍是 beta**。近期的修的都是工程细节：CuTe DSL 4.7–4.9 的废弃 API、SM90 + 非 128 KV tile 的 varlen block-sparse、hdim 256 的 backward、paged KV 的 CUDA graph capture。
- **backend 默认值是有分层的**：SGLang 把 SM100 的多模态 attention 默认从 `triton_attn` 改成 `fa4`，**SM90 仍默认 fa3**，而 **SM120（RTX 5090）继续用 triton_attn，因为 FA4 的 CuTe kernel 在 SM120 上编译有问题**（[PR #21595](https://github.com/sgl-project/sglang/pull/21595)）。
- 收益是分场景的：同一个 PR 里，低并发下 TTFT 降 10.5%、P99 降 16.6%，但 **TPOT 基本不变（6.81 → 6.84 ms）**——decode 阶段的 attention 本来就小，换 kernel 不动瓶颈。

---

### 10. 自己写的话，路线怎么排

| 阶段 | 做什么 | 达到什么 |
|---|---|---|
| 1 | FA2 结构 + `cp.async` 双缓冲（SM80） | 正确 + 50% 峰值 |
| 2 | 换 wgmma + TMA（SM90） | 70–80% |
| 3 | warp specialization + ping-pong + `setmaxnreg` | 85% |
| 4 | FP8（layout conformance + incoherent） | 1.3 PFLOPS 级 |
| 5 | 才轮到 tcgen05/TMEM/2-CTA（SM100）与 exp 模拟 | 71% of B200 |

> ⚠️ 不要一上来抄 FA4 的多 warpgroup 流水。它是为"MMA 比 softmax 快 2 倍"这个**特定失衡**设计的；在 SM80 上没有 TMEM、没有 2-CTA，这套复杂度只会让你更慢。

---

### 11. 验证清单

正确性：
- [ ] 与 Step 0 的 fp32 参考比 `max_abs_err`（BF16 通常 ≤ 1e-2，FP8 用 cos-sim ≥ 0.999）
- [ ] N 非 2 的幂、causal、GQA（Q 头数 ≠ KV 头数）、varlen（变长 batch）
- [ ] 因果 mask 的边界（`j == i` 那一格）
- [ ] 确定性：同一输入两次跑是否 bit-exact（FA4 有 deterministic 模式）

性能：
- [ ] `dram__bytes` 应 ≈ O(Nd)，与 N² 无关（这是 FA 的定义性指标）
- [ ] `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak` 应 > 60%
- [ ] 分别测 prefill（N 大）与 decode（M=1，N 为 KV 长度），两者最优 kernel 不同
- [ ] softmax 的 `MUFU` 占用（`sm__inst_executed_pipe_xu`）——这个高就是 FA4 那种瓶颈

常见错误：
1. `m`/`l` 用 fp16 存 → 长序列溢出或精度崩；
2. rescale 时用旧 `m` 而不是先更新 `m'`；
3. 最后忘了 `O /= l`，或者 `l` 的初始值设成 0 而 `m` 是 -inf（`exp(-inf - -inf) = NaN`，要特判）；
4. `cp.async` 的双缓冲索引和 `__syncthreads` 顺序错，导致读到半新半旧的 K；
5. 只测了美颜过的 N（如 4096），在 N=127 这种尾块上崩。

---

### 参考

- FA4 论文（arXiv 2603.05451，roofline 推导、exp 模拟精度表、2-CTA、LPT）：https://ar5iv.labs.arxiv.org/html/2603.05451
- PyTorch 博客，FlexAttention + FA4（实测 1.6–3.2×、causal 差距）：https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/
- FlashAttention-3 NeurIPS 2024 slides（1.6–3×、85%、1.3 PFLOPS FP8）：https://neurips.cc/media/neurips-2024/Slides/93328.pdf
- FA3 论文（warp-specialization + pingpong 的正式描述）：https://proceedings.neurips.cc/paper_files/paper/2024/file/7ede97c3e082c6df10a8d6103a2eebd2-Paper-Conference.pdf
- `fa4-v4.0.0.beta42` 发布说明（2026-12-01，仍是 beta）：https://newreleases.io/project/github/Dao-AILab/flash-attention/release/fa4-v4.0.0.beta42
- SGLang PR #21595（SM100 默认 fa4、SM90 仍 fa3、SM120 编译问题、实测 TTFT/TPOT）：https://github.com/sgl-project/sglang/pull/21595
- Hopper PTX 模板实现（288 线程 = 1 producer + 2 consumer 的具体划分）：https://github.com/bwiemz/NSL/blob/main/crates/nsl-runtime/src/cuda/kernels_hopper.rs
- FA3 异步原语的中文拆解（TMA / WGMMA / setmaxnreg / named barrier）：https://github.com/llm-infra-atlas/llm-infra-atlas.github.io/blob/main/docs/attention/fa/03_fa3_hopper_async.md
- 机器之心报道（"避免 90% 的 softmax rescaling" 的数字出处、2-CTA 共享操作数的通俗版）：https://eu.36kr.com/en/p/3711195049046148
