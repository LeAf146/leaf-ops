# SiluAndMul：接口、实现、优化与验证

本 README 集中算子使用说明、覆盖范围与历史验证状态；完整逐配置评分独立见 [benchmark.md](benchmark.md)。14 个阶段包含优化候选与功能扩展，不保证性能随编号递增。默认入口选择支持范围较广的 step03，row split 需显式 opt-in。

## 目录

- [目录与运行入口](#layout)
- [接口与数值契约](#implementation)
- [构建与复现](#reproduction)
- [优化阶段与覆盖范围](#coverage)
- [历史验证与限制](#status)
- [优化原理教程](#tutorial)
- [benchmark 与评分](benchmark.md)

<a id="layout"></a>
## 目录与运行入口

- `step*/kernel.cu`、`common/`：CUDA 实现与公共 ABI；阶段 `ANALYSIS.md` 保留取舍和复现说明，`libsilu.so` 为已有动态库。
- [build.sh](build.sh)：实际算子动态库构建入口，日志写入测试结果目录。
- [runtime.py](runtime.py)：ctypes 加载和调用；[dispatch.py](dispatch.py)：输入检查与形状选择，不依赖测试模块。
- [split_config.json](split_config.json)：由历史 4090 扫描提取的 opt-in split 选择，只作用于精确匹配的 dtype/激活/shape；不是跨硬件通用最优配置。不读取原始测试数据。
- [step13 编译实现](step13_compile_comparison/kernel.py)：实际 torch.compile 函数。
- [tests/SiluAndMul](../tests/SiluAndMul/README.md)：验证、benchmark、Sanitizer、结果生成工具与原始结果。

<a id="implementation"></a>
## 接口与数值契约

输入行是2d元素，输出d，支持gate/up half-split、reversed、interleaved。FP16/BF16，inner stride1；row stride可有padding，128/256bit阶段有额外对齐约束。narrow=1先窄化激活再乘up，与PyTorch拆分路径一致；narrow=0是另一种舍入语义。朴素两kernel天然中间窄化，拒绝narrow=0。输出与输入不允许相同基址，调用者应提供独立存储。

模型变体包括clamp、GPTOSS alpha、Kimi situ、GELU tanh和valid token mask。普通SiLU独立FP64参考<=2 ULP；精确expf的主路径在32x7168随机样本对PyTorch逐位一致。fast exp/ex2结果单独记录。GELU负尾部接近零时tanh FP32饱和产生较大ULP数字但绝对误差很小，因此rtol BF16 .01/FP16 .002+atol2e-5，仍保留ULP值。

量化组64/128，row-major或转置scale（转置leading stride16B对齐）。四级cp.async只接收整组、16B对齐、非交错布局，不支持项显式拒绝。独立模型参照、尾组、转置、1..5组短行、masked行均单独验证。

上游投影真实计算gate/up双累加，并将激活留在epilogue。权重交错由独立GPU reorder实际生成，MoE分专家与valid行。FP4采用软件E2M1编码、每16 E4M3 scale+FP32 tensor二级scale，SM89可执行；不是声称使用Blackwell原生FP4 MMA。step12同时输出FP8和FP4，计时也是双输出成本。

普通 Python 入口为 `dispatch.run(x,y,scratch=None,layout=0,act=0,fast=False,allow_split=False,valid=None,**params)`；写入调用者提供的 `y`，返回 `(stage,split)`。`fast=False` 使用精确 exp 路径；row split 默认关闭。底层 `runtime.run` 保留全部 ABI 参数供显式选择阶段使用。

<a id="reproduction"></a>
## 构建与复现

以下命令来自原开发 Linux 主机；`/root/cuda_ops/env.sh` 和 CUDA 路径需按本机环境调整。

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh all
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validation.py --bench
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validation.py --stage step06_model_variants --bench
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_quant.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_gemm.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_quant_gemm.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_contracts.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_extra.py
MAX_JOBS=1 TORCHINDUCTOR_COMPILE_THREADS=1 flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/benchmark_advanced.py
python ../tests/SiluAndMul/document_results.py

```

step04 用 CUDA 12.9 编译 SM100a；RTX 4090 不能执行。目标硬件入口见 [validate_sm100.py](../tests/SiluAndMul/validate_sm100.py)。测试输出均写入 [results](../tests/SiluAndMul/results/)，算子目录不再生成测试文件。结果生成器只刷新已有阶段分析中的计时表，不重写本 README 或 benchmark 报告。

<a id="coverage"></a>
## 优化阶段与覆盖范围

| 文档项 | 独立阶段 | 状态 |
|---|---|---|
| 两kernel标量基线 | step00_two_kernel | 编译运行通过 |
| 标量单kernel融合 | step01_scalar_fused | 编译运行通过 |
| 128-bit + packed双元素转换 | step02_vector128 | 编译运行通过 |
| row CTA + stride/alignment fallback | step03_row_alignment | 编译运行通过 |
| SM100 256-bit load/store | step04_vector256 | SM100a CUDA12.9编译通过，未运行 |
| 小batch row split | step05_row_split | split1/2/4/8实测 |
| 精度位置、三种exp、clamp/GPTOSS/Kimi/GELU、masked MoE、三种布局 | step06_model_variants | 186组记录通过；基础阶段794组通过 |
| FP8 group64/128、scale转置布局 | step07_fp8_quant | 编译运行通过 |
| 四级异步流水、launch_bounds | step08_four_stage_quant | cp.async四缓冲编译与短行尾部运行通过 |
| 上游GEMM epilogue | step09_gemm_epilogue | 编译运行与性能对比通过 |
| gate/up权重重排、同tile配对 | step10_weight_interleave | 同上，离线重排映射逐位核对 |
| MoE投影融合 | step11_moe_gemm | 编译运行及masked路由验证通过 |
| epilogue直接FP8/FP4+scale | step12_quant_gemm | 8组精度、6组计时；软件E2M1+双scale |
| torch.compile对比与推荐 | step13_compile_comparison | 实际Inductor编译，10组形状对比 |

普通验收：独立FP64参考，SiLU系列<=2输入dtype ULP；GELU饱和负尾部接近零时FP32 tanh舍入引起ULP放大，采用rtol BF16 .01/FP16 .002 + atol 2e-5，仍记录ULP，不宣称bit-exact。显式narrow=1对应先窄回激活再乘，narrow=0为单次输出舍入语义。朴素两kernel阶段天然有中间输入dtype舍入，仅narrow=1被验收。

多卡优化本算子无额外排除项，单卡多 CTA 方案未排除。


<a id="status"></a>
## 历史验证与限制

历史 RTX 4090 / SM89 记录包含：基础阶段 794 组、模型变体 186 组、量化与流水 192 组、GEMM/重排/MoE 24 组、FP8/FP4 双输出 8 组，以及 PyTorch 精确路径逐位对照 36 组。历史附加检查包括 padding、masked 量化、空 d、非法 limit/Kimi 参数；普通与融合驱动的四项 Sanitizer 报告为零错误。它们描述当时快照，不代表本次目录迁移后重新运行或当前源码已重新验收。

历史 row split SiLU/GELU 240 组、FP8 两路径各 40 组、投影融合每阶段 6 组、compile 10 组、双格式量化 GEMM 6 组计时保留在测试目录。普通主线的 step06 计时仅覆盖默认 SiLU，不代表其全部模型变体；step12 有耗时而缺等价双格式未融合基线。详细覆盖和 N/A 原因见 [benchmark](benchmark.md)。

计时为 CUDA Graph 内事件、5 次预热与 20 个有效样本，保留中位数及原始数组；属于热输入 GPU kernel/链路时间，不等于模型端到端吞吐。首次 torch.compile 编译成本不含在计时内。NCU 硬件计数器受权限限制，未获得真实 DRAM 带宽利用率。量化选择需看形状，四级流水并非普遍更快；自写投影融合也不保证优于成熟 GEMM。精确/快速 exp、激活舍入和双格式输出契约不得混用评分。

step04 仅 CUDA 12.9 / SM100a 交叉编译，原生 256-bit 指令证据不替代目标硬件正确性及性能。历史同步清单见 [maintenance](../tests/SiluAndMul/maintenance/)，描述迁移前快照。

<a id="tutorial"></a>
## 优化原理教程

以下保留原教程思路、示意代码与外部参考；外部性能数字、峰值、收益和阈值属于调研背景，不是本项目的实测承诺。示例不替代阶段实现；舍入及布局以本 README 契约为准。检查清单是建议，并非全部已测达标。

### 0. 问题与形状

```
out[..., i] = silu(gate[..., i]) * up[..., i]
silu(x) = x · σ(x) = x / (1 + e^{-x})
```

输入 `[..., 2d]`，输出 `[..., d]`。

**先确认布局，这是最容易静默错的地方**（vLLM 里就有三种）：

| 名字 | 输入排布 |
|---|---|
| `silu_and_mul` | `[gate(d), up(d)]` — 前一半 gate |
| `mul_and_silu` | 前一半 up，后半 gate（act 作用在后半） |
| `swigluoai_and_mul` | **交错** `[gate0, up0, gate1, up1, ...]` |

真实参数：d = 7168（Llama-3-8B 的 FFN），bf16，每 token 输入 28 KB、输出 14 KB。

**算术强度 ≈ 0.3 FLOP/Byte** → 铁定的 memory-bound。唯一有意义的指标是**有效带宽**。

| 场景 | 理论时间（3d = 43 KB/token，H100 3.35 TB/s） |
|---|---|
| 1 token | 12.8 ns（远小于 launch 的 3–5 µs） |
| 512 token | 6.6 µs |
| 8192 token | 105 µs |

注意第一行：**decode 时这个 kernel 永远被 launch 成本支配**。这决定了后面的分叉。

---

### 1. Step 0 — 朴素实现（两个 kernel，标量）

```cuda
__global__ void silu_kernel(T* x, int64_t n) {          // 原地
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float v = (float)x[i]; x[i] = (T)(v / (1.f + expf(-v))); }
}
__global__ void mul_kernel(T* out, const T* up, int64_t n) {
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (T)((float)out[i] * (float)up[i]);
}
```

**流量**：5d（读 gate 写 gate 读 gate 读 up 写 out）。**2 次 launch**。

**这就是很多手写引擎的实际水平**。有个真实的对照数据：某自研引擎的 `SiluAndMulKernel` 每次 launch **22.6 µs**，而 vLLM 的 `act_and_mul_kernel` 是 **2.42 µs** —— **9×**，且 launch 次数完全相同（2.00 vs 1.98）。差的不是算法，是向量化和 kernel 形态。

---

### 2. Step 1 — 单 kernel 融合（5d → 3d）

```cuda
__global__ void silu_and_mul_kernel(T* out, const T* in, int d) {
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;   // i ∈ [0, d)
  if (i < d) {
    float g = (float)in[i], u = (float)in[d + i];
    out[i] = (T)(g / (1.f + expf(-g)) * u);
  }
}
```
`grid = ceil(d / 256)`，`block = 256`。

**收益**：5d → 3d（读 2d、写 d），launch 2 → 1。

**为什么还慢**：每个线程只处理 1 个 bf16 元素 → 一次 2 字节的访存请求。硬件的最小事务是 32B sector，虽然相邻线程会合并（coalescing），但**指令数**是 8× 的：每元素一条 `LDG`、一条 `STG`、一条 `expf`。SM 的指令发射能力先被打满，远没到带宽。

---

### 3. Step 2 — 向量化：这一步直接决定成败（3d 不变，带宽利用率 3→90%）

一个线程处理 8 个 bf16 = 128 bit：

```cuda
struct alignas(16) pack8 { T e[8]; };

const pack8* in_g = reinterpret_cast<const pack8*>(in);
const pack8* in_u = reinterpret_cast<const pack8*>(in + d);
pack8*       out_v = reinterpret_cast<pack8*>(out);

for (int i = tid; i < d / 8; i += stride) {
  pack8 g = in_g[i], u = in_u[i], r;
#pragma unroll
  for (int j = 0; j < 8; j += 2) {              // 成对：用 bf162 的 packed 指令
    float2 gf = cast_to_float2(g2);              // bf16x2 → float2
    float2 uf = cast_to_float2(u2);
    gf.x = gf.x / (1.f + __expf(-gf.x));         // ← 用 __expf 而不是 expf
    gf.y = gf.y / (1.f + __expf(-gf.y));
    gf.x *= uf.x; gf.y *= uf.y;
    r2 = cast_to_packed(gf);                     // ← 注意：这里乘在 fp32 上，和 vLLM 不一致
  }
  out_v[i] = r;
}
```

**收益**：vLLM 的实测就是这条路 —— 2.42 µs vs 标量版的 22.6 µs。**~9×**。

**三个细节**：

1. **`__expf` / `ex2.approx`** 而不是 `expf`：前者是 SFU 单指令，后者是一串多项式。对 bf16 输出精度绰绰有余。
2. **`128-bit` vs `64-bit`**：8 元素一次正好对齐到 L2 的 32B sector 边界，不会有半 sector 浪费。
3. **精度位置**（见 Step 6）：上面代码在 fp32 里乘，vLLM 是**先窄回 bf16 再乘**。这是有意为之，不是笔误。

---

### 4. Step 3 — 一行一 CTA + 对齐兜底

向量化之上还有两个坑：

**（1）grid 的形状**。用 `grid = ceil(numel / (256*8))` 的一维网格会跨行，读 `in[d+i]` 时地址跳变。vLLM 的做法是 **`grid = num_tokens`，一行一个 CTA**：

```cuda
dim3 grid(num_tokens);
dim3 block(std::min(d / vec_size, 1024));
// kernel 内：const T* x_ptr = input + token_idx * 2 * d;
//           const T* y_ptr = x_ptr + d;  ← 天然连续，不需要 2D 索引
```
这样每行的两段都是连续访问，且行内的 tail（`d % vec != 0`）容易处理。

**（2）对齐**。这是**真实事故**：vLLM 的 launcher 原来只看行宽 `d % vec_size == 0` 就走向量路径，结果遇到"从某个奇数 offset 切出来的 view"（比如 `input[1:]` 的 contiguous 视图）指针没对齐 → `misaligned address` → **整个 CUDA context 变砖**，不可恢复。修复是同时检查输入和输出指针：

```cpp
bool use_vec = (d % vec_size == 0) && is_aligned(in_ptr, 16) && is_aligned(out_ptr, 16);
if (!use_vec) { /* 标量 fallback，慢但正确 */ }
```

**教训**：融合 kernel 的输入经常是上游 GEMM 输出的 view，offset 不可控。**永远要留标量路径**。

---

### 5. Step 4 — 256-bit 访问（SM100 专属加分项）

Blackwell 支持 256-bit 的 `LDG.256` / `STG.256`。vLLM 的门槛写得很明确：

```cpp
int support_vec = (CUDA_VERSION >= 12090 && cc_major >= 10 && num_tokens > 128)
                  ? vllm::VecTraits<true>::ARCH_MAX_VEC_SIZE    // 256 bit
                  : vllm::VecTraits<false>::ARCH_MAX_VEC_SIZE;  // 128 bit
```

三个条件缺一不可：
- `CUDA_VERSION >= 12.9`：PTX 才暴露；
- `cc_major >= 10`：只有 datacenter Blackwell 有此指令；
- `num_tokens > 128`：小 batch 下宽访问的收益被延迟掩盖，反而多占寄存器。

**收益**：指令数再减半，带宽利用率从 ~90% 逼近 ~95%。**这是边际优化，不是主线。**

---

### 6. Step 5 — 小 batch 的反向优化：把一行拆给多个 block

前面都是"一个 CTA 一行"。到 decode（T = 8, d = 7168），一共只有 8 个 CTA —— 148 个 SM 空着 140 个。

FlashInfer 的 `act_and_mul_split_kernel` 把一行切成 `split` 段，让 `blockIdx.x = row * split + chunk`（同一行的 block 在 grid 里连续，保住 L2 局部性）。

实测（PR #5614）：

| 情况 | 结果 |
|---|---|
| `silu_and_mul`，512 tokens，d ∈ [3584, 8192] | **最多 1.18×** |
| `gelu_tanh_and_mul`，同条件 | **慢 2–7%** |

**为什么 gelu 反而慢**：GELU 的 `erf`/`tanh` 比 silu 贵得多，拆行后每个 block 的 tail 效应和重复的 cosntant load 摊不回来。

**结论**：这不是"通用优化"，是**按 dtype + 激活函数 + shape 分情况**的调优。要做就做成可配置的 `split`，在目标形状上扫。

---

### 7. Step 6 — 精度：别在"优化"里偷偷改语义

三个层次，越往下越"快"，也越容易对不上：

**（1）乘法的精度位置**（vLLM 的选择）：

```cuda
// vLLM: 先窄回输入 dtype 再乘 —— 和 PyTorch `F.silu(x[..:d]) * x[.., d:]` 逐位一致
return (scalar_t)(ACT_FN(gate, alpha) * ((float)up + beta));
// ACT_FN 返回时已经窄化过，所以乘法是 (bf16 * float) → 提升到 float 再窄化
```
上游注释写得很明白：因为 `F.silu` 作用在 bf16 张量上返回 bf16，所以参考实现里乘法的一侧本来就是 bf16。**你要 bit-exact 就得跟着来**；要峰值带宽就在 fp32 里乘，接受 1 ULP 差异。

**（2）`exp` 的实现**：`expf`（精确）→ `__expf`（SFU）→ `ex2.approx.ftz`（更快，flush-to-zero）。对 bf16 输出，三者差异都在 1 ULP 内；对 fp8 输出更无所谓。

**（3）融合的数学变体**（不要自己发明）：

| 变体 | 公式 | 出处 |
|---|---|---|
| `silu_and_mul_clamp` | `silu(min(g,L)) * (clamp(u,±L) + β)` | Qwen 系列 |
| `swigluoai_and_mul` | `(u+1) * g·σ(αg)`，gate 上限 L、up 限 ±L | GPT-OSS |
| `situ`（Kimi） | `β·tanh(g/β)·σ(g) * (linear_beta·tanh(u/linear_beta))` | Kimi-K3 |

---

### 8. Step 7 — 向下融合：FP8 block 量化（省 3d）

GEMM 要的输入是 fp8 + per-1×128 scale。不融合的话就是"写 bf16 → 再读 → 量化"，白跑 3d。

```cuda
// 与激活同一个循环里做完：每 128 个元素一组
float amax = warp_absmax(v[0..127]);
float iscale = 448.f / fmaxf(amax, 1e-12f);
#pragma unroll
for (int j = 0; j < 128; ++j) q[j] = cvt_e4m3(n[j] * iscale);
scale_out[group] = 1.f / iscale;
```

vLLM 的 `fuse_act_quant` pass 就是自动把 `Activation + Linear` 的边界替换成这个融合算子（`ActivationQuantFusionPass` / `SiluMulBlockQuantPattern`，支持 group_size 128 / 64、支持 scale 转置布局）。FlashInfer 侧叫 `silu_and_mul_quant`。

**收益**：省掉"bf16 写 + bf16 读"两次全量往返。在小 d 时是主要收益。

---

### 9. Step 8 — 向上融合：进 GEMM 的 epilogue（真正的 2×）

这是唯一能突破"3d 带宽下限"的办法——因为 **3d 本身就不该存在**。

SGLang 的 PR 描述写得比我能写的好：

> The middle step is pure data movement dressed as compute — it round-trips the entire intermediate tensor through HBM to apply an elementwise function whose inputs the up-GEMM already had sitting in registers.

三种实现形态：

| 实现 | 做法 | 实测 |
|---|---|---|
| SGLang #32944（Triton MoE） | up-GEMM 的 epilogue 里直接算 `silu*up`，只写半宽结果 | 省掉一次全宽 HBM 往返 + 一次 launch |
| vLLM #52429（Triton W13） | **加载权重时把 gate/up 行交错排列**，让一对落在同一个 GEMM 输出 tile 里，epilogue 里算 SwiGLU，只存半宽 | M=1 时 **+7.3%**；**M=8 时变慢** |
| TensorRT-LLM `_fused_gate_up_swiglu` | CuteDSL dense kernel，SwiGLU 在 epilogue，还能直接出 FP4 + scale | 有 `fp4_out` 变体，省掉 bf16→fp4 的再一次量化 |

**⚠️ 关键的工程约束**：要让 gate 和 up 落在同一个 CTA tile 里，必须**在权重加载时重排**（vLLM 的做法）或者要求 N 方向 tile 覆盖 2d。前者改变了权重布局（要同步改 `load_weights`），后者限制了 tile 大小。两条路都有代价，不是"加个函数"就行。

**而且收益是 shape 相关的**：M=1 赚 7%，M=8 就亏——因为融合让每个 CTA 的寄存器压力和指令数上升，中等 M 时 GEMM 本身的 occupancy 掉下来了。

---

### 10. Step 9 — 什么时候不该做

- **M 很小、d 很小**：这个 kernel 本身只有 1–2 µs 时，融合 GEMM 的复杂度不值得。
- **激活函数非 silu**（gelu/geglu）：拆行优化会亏（Step 5 的实测），epilogue 融合的收益也小。
- **已经有 triton `poi_fused` 生成物**：vLLM 里 triton 的 `triton_poi_fused_mul_silu_slice` 是 2.47 µs，手写 `act_and_mul_kernel` 是 2.42 µs——**几乎一样**。花时间手写这个不划算，收益在别处。

---

### 11. 验证清单

正确性：
- [ ] 三种布局（half-split / reversed / interleaved）分别对拍
- [ ] `d` 不是 8 的倍数、`d` 很小（< 8）、`num_tokens = 0`
- [ ] 指针非 16B 对齐（用 `input[1:]` 造一个 view）
- [ ] 与 PyTorch `F.silu(x[:d]) * x[d:]` 的 **bit-exact** 比较（注意乘法精度位置）
- [ ] clamp / alpha / beta 变体的边界（`limit = 0`、负数）

性能：
- [ ] `dram__throughput.avg.pct_of_peak_sustained_elapsed > 85%`（大 batch 时）
- [ ] 分别测 T ∈ {1, 8, 128, 512, 8192}，看是否需要 row-split
- [ ] `smsp__inst_executed.sum` 在向量化前后应差 ~8×（诊断向量化是否真的生效）
- [ ] 端到端对比：这个 kernel 占 token 总时间的百分比（通常 <3%，所以别过度优化）

常见错误：
1. 只查 `d % vec == 0` 不查指针对齐 → misaligned fault（真实事故）；
2. `grid = numel/vec` 造成跨行，`in + d + i` 越界；
3. `expf` 而不是 `__expf`，把 kernel 拖成 SFU 串行；
4. 融合量化时 scale 用了 per-tensor 而不是 per-128，精度掉但没人发现；
5. **gate 和 up 搞反**（这个错不会崩，只会让模型变笨）。

---

### 参考

- vLLM `csrc/activation_kernels.cu`（`act_and_mul_kernel`、packed 路径、256-bit、量化变体的全部实现）：https://raw.githubusercontent.com/vllm-project/vllm/main/csrc/activation_kernels.cu
- vLLM PR #65012（向量化只查行宽不查对齐 → misaligned address，CUDA context 变砖）：https://app.semanticdiff.com/gh/vllm-project/vllm/pull/65012/overview
- FlashInfer PR #5614（按行拆分 block：silu 最多 1.18×，gelu_tanh 慢 2–7%，实测 4.96 µs / 1.4 MB ≈ 280 GB/s）：https://github.com/flashinfer-ai/flashinfer/pull/5614
- vLLM PR #52429（SwiGLU 进 Triton W13 epilogue，权重行交错，M=1 +7.3% / M=8 变慢）：https://app.semanticdiff.com/gh/vllm-project/vllm/pull/52429/overview
- SGLang PR #32944（MoE up-GEMM epilogue 融合，"pure data movement dressed as compute"）：https://github.com/sgl-project/sglang/pull/32944
- TensorRT-LLM `gated_mlp.py`（`_fused_gate_up_swiglu`，CuteDSL epilogue，`fp4_out` 变体）：https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/refs/heads/main/tensorrt_llm/_torch/modules/gated_mlp.py
- vLLM 融合 pass 文档（`fuse_act_quant` 的 `SiluMulBlockQuantPattern`）：https://docs.vllm.ai/en/stable/api/vllm/compilation/passes/fusion/act_quant_fusion/
- 手写引擎 vs vLLM 的实测对照（22.6 µs vs 2.42 µs，9×）：https://raw.githubusercontent.com/mudler/vllm.cpp/refs/heads/main/.agents/specs/moe-silu-vectorize.md
- vLLM PR #61073（`QuantizedActivation` 契约 + `maybe_fused_norm_quant`，量化融合的工程面）：https://app.semanticdiff.com/gh/vllm-project/vllm/pull/61073/overview
