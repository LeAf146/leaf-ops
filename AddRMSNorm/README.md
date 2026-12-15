# AddRMSNorm：接口、实现、优化与验证

本目录的正式总览集中于本 README；逐阶段性能评分和完整配置明细独立保留在 [benchmark.md](benchmark.md)。12 个阶段是优化方案与功能扩展的探索，不是性能必然递增的流水线。当前 RTX 4090 默认分派选择 step3；step4e 与之接近，其余驻留/warp 方案的负收益均保留。

## 目录

- [目录结构与入口](#layout)
- [接口与数值契约](#implementation)
- [构建与复现](#reproduction)
- [优化阶段与覆盖范围](#coverage)
- [验证状态与测量限制](#status)
- [优化原理教程](#tutorial)
- [逐阶段 benchmark 与分数](benchmark.md)

<a id="layout"></a>
## 目录结构与入口

- `step*/kernel.cu`：阶段算子实现；`ANALYSIS.md` 记录瓶颈、取舍与命令，`librms.so` 为已有构建产物。
- [common/api.cuh](common/api.cuh)、[runtime.py](runtime.py)、[dispatch.py](dispatch.py)：公共接口、动态库调用和形状/架构分派。
- [build_stages.sh](build_stages.sh)：新版动态库构建入口，日志写入测试结果目录。
- [tests/AddRMSNorm](../tests/AddRMSNorm/README.md)：验证、benchmark、Sanitizer 驱动与原始结果；早期 standalone 程序和 harness 位于其 `legacy/` 子目录。

<a id="implementation"></a>
## 接口与数值契约

输入和残差均为FP16/BF16的[M,H]，gain为[H]；x原地输出norm，residual原地写回舍入后的x+residual。允许不同row stride和非16B对齐基址，要求内层stride为1。双输出与gain存储重叠拒绝。M=0不发射，H<=0非法。平方和FP32，eps在均值外加后rsqrt。Gemma通过gemma=1选择1+gain。

通用接口 rms_run(x,r,w,scratch,M,H,xstride,rstride,ystride,eps,dtype,variant,policy,gemma,stream)。dtype0=BF16，1=FP16；ystride必须=xstride；policy0自适应，1固定batch-invariant，64/128/256/512/1024可手动扫描。step6/7有单独融合接口rms_quant/rms_gemm，不允许误走普通rms_run：后者显式notSupported而非静默fallback。

所有普通阶段支持H<=16384（step0-3更宽也可，但验收以文档范围为准）。TMA要求H%128=0、stride16B对齐、SM90；完全不在4090运行。norm-GEMM要求N<=4096，未落地中间norm，采用数学折叠语义，SIMT和TF32路径分开说明。

<a id="reproduction"></a>
## 构建与复现

```bash
cd /root/cuda_ops/AddRMSNorm
source /root/cuda_ops/env.sh
bash build_stages.sh all
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validation.py --bench --full
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validate_contracts.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/validate_fusions.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/benchmark_fusions.py
flock -x /tmp/cuda_ops_gpu.lock python ../tests/AddRMSNorm/benchmark_gemm.py
python ../tests/AddRMSNorm/document_results.py  # 仅刷新阶段计时段，保留已有分析结构
```

SM90的单独验证命令见step5分析。编译器12.9可编译SM90a，但这里只报告编译，不报告Hopper性能。

默认环境记录为 CUDA 12.8、GCC 11.4、Python 3.12、PyTorch 2.8；TMA 另用 CUDA 12.9。实际依赖见 [项目总览](../README.md)和阶段构建命令。命令中的 `/root/cuda_ops` 和环境脚本属于原开发主机配置，需按本机安装调整。

计时使用 CUDA Graph 内 external events，普通主线 5 次预热、20 个有效样本；每个样本先恢复输入，恢复位于事件区间外。属于热输入 GPU kernel/链路耗时，不代表冷缓存或整模型吞吐。完整公式、输入数据 SHA256、逐配置结果和缺失项见 [benchmark](benchmark.md)。

Nsight Compute 受 ERR_NVGPUCTRPERM 限制，未获得真实 DRAM 流量、SM/Tensor 利用率；教程中的理论流量和性能目标不是硬件计数器结果。FP8 融合基线为本项目 step3 + PyTorch 分组量化链，大 M 约 4× 的比率包含参考链多 kernel 和转换成本，不能推为相对成熟库的收益。norm-GEMM SIMT/TF32 WMMA 在所测形状均慢于等价未融合参考，不推荐据此替换高性能 GEMM。

默认 dispatch 选择 step3；`prefer_tma` 仅允许在满足约束的 SM90 大 M 形状选择 step5。阈值可调但未经目标硬件校准，不宣称最优。

<a id="coverage"></a>
## 优化阶段与覆盖范围

| 文档优化/要求 | 对应独立阶段 | 验证状态 |
|---|---|---|
| 三 kernel、残差写回、FP32平方和 | step0_naive_3kernel/kernel.cu | RTX4090 FP16/BF16运行验证 |
| add+sumsq融合，两 kernel | step1_add_sumsq | 同上 |
| 单kernel两趟、CTA级规约和屏障 | step2_fused_two_pass | 同上 |
| 128bit访存、指针对齐、stride与尾部回退 | step3_vector_policy | 同上，含offset1和stride+3/+5 |
| 小/大M的1024/256策略、batch-invariant固定规约 | step3_vector_policy | 跨独立M={1,32,257}输出逐位一致 |
| 寄存器整行驻留 | step4a_register_resident | 运行验证，资源报告保留 |
| shared整行驻留 | step4b_shared_resident | 运行验证 |
| 一warp一行、多个warp处理多行、无block同步 | step4c_warp_rows | 运行验证，H大spill负收益保留 |
| 冗余读取整行后warp规约 | step4d_redundant_warps | 原地安全版与无屏障outplace版均运行验证 |
| 组合向量化与寄存器驻留（继续调优） | step4e_vector_resident | 运行验证 |
| warp specialization、DMA-ahead、两级buffer、TMA load/store、mbarrier | step5_tma_pipeline | SM90a CUDA12.9编译通过；当前SM89不运行 |
| 按M选择普通/流水版本、可调阈值 | dispatch.py | 对支持形状与架构显式分派；SM90分支未实机 |
| FP8 1x128量化、column-major且16B stride对齐scale | step6_fp8_quant | 36组精度布局检查，30组形状计时 |
| RMS折入GEMM mainloop、norm推迟epilogue | step7_norm_gemm | SIMT/TF32 WMMA两条真实路径；32组精度、16组链路计时 |
| TP all-reduce融合 | 不实现 | 需要多卡，按用户要求排除；单卡多CTA未借此排除 |
| eps位置、Gemma 1+gain、FP32平方和 | common与验证脚本 | 运行验证 |
| 空M、H非8倍数、非连续stride、偏移/alias | [validation.py](../tests/AddRMSNorm/validation.py)、[validate_contracts.py](../tests/AddRMSNorm/validate_contracts.py) | 检查；重叠输出显式返回invalid value |
| M={1,32,1024,8192,65536}×H={2048,4096,7168} | [测试结果各 timings 文件](../tests/AddRMSNorm/results/) | 所有普通阶段完整FP16/BF16矩阵；原始样本保留 |
| 硬件流量/吞吐利用率 | 未获得 | ncu ERR_NVGPUCTRPERM；不以模型推算代替计数器 |

语义契约：先将残差和舍入至输入dtype，再对保存的残差做FP32平方和。所有普通阶段、量化阶段统一。residual要求逐位一致，norm输出相对独立FP64参考≤2输入dtype ULP。原始示例混用了未舍入残差平方和，该差异不能凭“融合”忽略。

norm-GEMM单独定义为数学折叠语义：中间norm不舍入落地，因此不能要求和显式BF16中间张量版本bit-exact。FP8转换允许≤1 FP8 ULP边界误差，scale严格对照保存norm。TMA阶段的编译成功只证明工具链接受其代码和指令，硬件正确性/性能仍待Hopper验证。

<a id="status"></a>
## 验证状态与测量限制

历史验收记录覆盖 12 个阶段（step0、1、2、3、4a/b/c/d/e、5、6、7）：普通阶段 FP16/BF16 共 432 组精度/布局记录，另验证 Gemma、空 M、别名拒绝、跨 batch 确定性及 padding；量化 36 组精度与 30 组计时，folded GEMM 32 组精度与 16 组计时。无屏障 outplace 只有正确性记录，不包含独立性能对照。纯 CUDA 驱动 memcheck/racecheck/synccheck/initcheck 历史报告为零错误。

step5 的 TMA load/store 与两 stage full/empty mbarrier 流水经 CUDA 12.9 SM90a 交叉编译，SASS 包含 UTMALDG/UTMASTG；RTX 4090 未执行该路径，Hopper 正确性和性能仍未验证。纯 CUDA 安全检查与 PyTorch 参考的 racecheck 日志应区分；后者历史 54 项指向 at::native::reduce_kernel。

历史记录中最终代码已重建，最后 API 变更为 host 参数检查，内核与当时已运行 Sanitizer 的版本一致；该结论仅描述当时快照。本次文档统合没有重建内核或重新运行 GPU 测试，当前源码变更不能仅靠历史结果认定已验收。原始记录见 [测试结果](../tests/AddRMSNorm/results/)，迁移前同步清单在 [维护归档](../tests/AddRMSNorm/maintenance/)。

<a id="tutorial"></a>
## 优化原理教程

以下保留原教程的代码示意、优化思路和外部参考，并按本项目舍入与原地安全契约纠正。外部 GPU 峰值、库实现、收益与阈值属于调研背景，不是本项目实测；示意代码不替代阶段内核。教程检查项是验证建议，不能视为已测达标。

### 0. 约定与性能模型

#### 0.1 问题

```
h_t = h_{t-1} + x_t                          # [T, H] 残差，pre-norm 结构里必须保留
y   = h_t * rsqrt(mean(h_t^2) + eps) * g     # g 是 [H] 的 gain
```

**两个输出**：`h_t` 写回 residual 缓冲区，`y` 写到 output。签名天然是"双输入双输出原地改写"：

```cuda
// vLLM 的实际签名：input 既是 x 的输入，也是 y 的输出；residual 原地更新
void fused_add_rms_norm(Tensor& input, Tensor& residual, Tensor& weight, double eps);
```

额外物化中间张量增加读写，但是否抵消融合收益取决于形状、缓存与启动成本，应以实测判断。

#### 0.2 硬件基线（用 roofline 记账，不跑之前先算）

| GPU | HBM 带宽（标称） | SM | BF16 稠密 |
|---|---|---|---|
| A100 SXM | 2.0 TB/s | 108 | 312 TFLOPS |
| H100 SXM | 3.35 TB/s | 132 | ~989 TFLOPS |
| B200 | ~8 TB/s | 148 | 2.25 PFLOPS |

H = 4096，BF16 单张量每行 8 KiB。大批量通常主要受数据搬运影响，小批量也可能受启动、规约和指令延迟影响。下表沿用原教程简化的 H 倍数记账，不含 gain、scratch 等完整流量，不是本项目实测的 DRAM 字节数。

| 每 token 流量 | H100 上 1M token 的理论耗时 | 备注 |
|---|---|---|
| 6H = 48 KB | 14.3 ms | 朴素三 kernel |
| 5H = 40 KB | 11.9 ms | 去掉一次多余的全行读 |
| 4H = 32 KB | **9.5 ms** | 融合单 kernel 的理论下限 |
| 3H = 24 KB | 7.2 ms | 只有"把 norm 推迟到下游 GEMM"才能达到 |

这些带宽推算是理想模型，不代表本项目实测；缓存和访存效率需独立测量。

#### 0.3 launch 成本

单 kernel 启动 3–5 µs。prefill（T 大）时 9.5 ms 量级，launch 可忽略；**decode（T = batch × 1）时一个 kernel 只搬 32 KB × T，可能只有几 µs**，此时 launch 就是主要成本——后面 §6 的分叉就来源于此。

---

### 1. Step 0 — 朴素实现（三个 kernel，正确性基线）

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

**可优化的成本**：
1. sumsq 把 h 完整重读了一遍，而 add 刚刚写过它——数据还在 L2 里，白读；
2. 三次 launch 串行，中间有两次全量同步点；
3. `norm_kernel` 又要重读 h。

**这一步的价值**：它是后面所有优化的**对拍基准**。先满足本项目的舍入及误差契约，再谈优化；norm 不要求与 FP64 参考逐位一致。

---

### 2. Step 1 — 融合 add 与 sumsq（6H → 5H）

把"写 h"和"算 Σx²"合并到同一趟循环里，因为平方和只需要寄存器里的中间值：

```cuda
__global__ void add_sumsq_kernel(T* h, const T* x, float* ss, int H) {
  float s = 0.f;
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    float v = (float)h[j] + (float)x[j];
    h[j] = (T)v;
    s += (float)(T)v * (float)(T)v;   // 先舍入残差，再累加平方和
  }
  ss[blockIdx.x] = block_reduce_sum(s);
}
```

**收益**：6H → 5H（-17%），launch 3 → 2。

**验证**：ncu 看 `dram__bytes.sum`，应该正好是 5 × T × H × 2。

**为什么还不够**：还剩两次全量 pass，而第二次（normalize）读的 h 是第一次刚写过的——本来可以留在片上。

---

### 3. Step 2 — 单 kernel 两趟循环（5H → 4H，但只对 cache 友好时成立）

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
      ss += (float)s[j] * (float)s[j];   // 对已舍入残差做 fp32 累加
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

**但注意**：第二次读 `h` 只有在 **L1/L2 命中** 时才是"免费"的。一行 8 KB，CTA 刚写过、还在 L1 里的概率取决于 block 大小和 SM 上并发 CTA 数。T 很大时 L2 会被别的 CTA 冲掉，实测会退化成 5H。下一节尝试用片上驻留替代重读，但收益必须实测。

**验证**：对比 `dram__bytes.sum` 是 4H 还是 5H；对比 `l1tex__t_sectors` 的命中率。

---

### 4. Step 3 — 向量化与 block size 策略（把 4H 真正跑满带宽）

单看流量不变，这一步解决**能不能打满带宽**。

1. **128-bit 访问是硬要求**：bf16 用 8 元素 packed load/store。vLLM 的判据是 `hidden % 8 == 0 && 指针 16B 对齐 && stride 对齐`，否则落回标量路径（这正是很多"融合了反而更慢"的真实原因）。
2. **CUDA 标量路径也要留**：`H % 8 != 0` 的形状（如 7169）必须能跑，只是慢。
3. **block size 随 T 变**（vLLM 实测策略，见 `csrc/layernorm_kernels.cu`）：

   ```cpp
   const int max_block_size = batch_invariant ? 1024 : ((num_tokens < 256) ? 1024 : 256);
   dim3 block(std::min(H / VEC, max_block_size));
   ```
   T 小时用 1024 线程（一个 CTA 吃满一行，减少尾部浪费）；T 大时降到 256，让更多 CTA 同时在 SM 上做 memory-level parallelism。
4. **确定性陷阱**：block size 依赖 T，会让不同 batch 的规约顺序不同、结果不 bit-exact。vLLM 的 `batch_invariant` 模式把 block 锁死 1024 就是为此。做 RL / 复现实验必须注意。

**验证**：`dram__throughput.avg.pct_of_peak_sustained_elapsed` 应 > 80%；`smsp__inst_executed` 里标量路径的指令数应显著下降。

---

### 5. Step 4 — 让第二趟不再回 HBM（寄存器/共享常驻）

两种做法，按 H 大小选：

**A. 整行驻留寄存器**（H ≤ 线程数 × 单线程元素数，典型 H ≤ 4096、1024 线程 × 4 元素）：

```cuda
float v[4];                      // 4 个元素/线程，全程不重读
// 第一趟存下，规约后直接从 v 算 y
```
代价：寄存器压力上升，occupancy 下降。H = 7168 时 7 元素/线程就撑得住，H = 16384 就不行了。

**B. 整行驻留 shared**（H × 2B ≤ 48 KB，几乎覆盖所有 LLM 的 H ≤ 16384）：
第一趟写 shared，规约后从 shared 读。彻底不碰 HBM 第二次。

**C. Warp 映射与冗余规约**：step4c 一 warp 处理一行，多个 warp 处理不同行，无需 block 屏障，但大 H 时寄存器压力很高。step4d 是多个 warp 各自重读并规约同一行、分担输出；原地路径必须保留屏障避免读写竞态，只有独立 outplace 接口可以去掉屏障。重复读取是否命中 L1 未实测。两者是不同方案。

**预期与结果**：减少重读是目标，不能保证更快；step4a/b/c/d 的固定测试集汇总均低于 step3，step4e 与 step3 接近。阶段编号不代表性能单调上升，完整结果见独立 benchmark。

**验证**：构造 T = 64K 的压力测试，看 `dram__bytes` 是否仍等于 4H（退化的话会是 5H）。

---

### 6. Step 5 — 分叉：M 小和 M 大，最优形态不是同一个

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

### 7. Step 6 — 不再单打独斗：把邻居吞进来（真正的天花板）

还可尝试融合相邻量化或 GEMM，减少中间张量与启动；收益需按完整等价任务比较。

#### 7.1 向下：融合 FP8 1×128 block 量化

FlashInfer 的 `fused_add_rmsnorm_fp8_block_quant` 就是这个形态：一次 pass 同时产出 **normed_out（bf16）**、**out（fp8）**、以及 **per-1×128-block 的 fp32 scale**，而且 scale 排成 **column-major、TMA 对齐**的布局给 `deep_gemm` 直接用。

```cuda
// 每 128 个元素一组：amax → scale = amax / 448 → 量化
float amax = warp_absmax(v[0..127]);
float scale = fmaxf(amax / 448.f, 1e-12f);
uint8_t q = cvt_e4m3(v * (1.f / scale));
```
收益：省掉"bf16 写 + 再读 + 量化"两次全量往返（3H）。

#### 7.2 向上：融合 TP 的 all-reduce

`fuse_allreduce_rms`：all-reduce 和 norm 的规约共享同一个同步点，不用等 all-reduce 落地再起一次 kernel。vLLM 文档给的端到端增益是 **5–20%**（O2 级，Hopper/Blackwell + TP > 1，支持 FP16/BF16、FP8 静态、NVFP4）。

#### 7.3 更远：把 norm 折进下游 GEMM

- **FlashNorm**（arXiv 2407.09577）：用数学等价变换把 RMSNorm 吸收进相邻线性层；论文里提到 CUTLASS-backed 的"RMS 累加在 mainloop、归一化推迟到 epilogue"的融合 kernel 正在做。
- **PyTorch 的 "Towards Free Normalization"**（2026-07）：把 normalization 融进 GEMM/attention kernel 的 mainloop，用 TLX 写 warp-specialized GEMM。它的硬限制写得很直白：融合要求一个 CTA 覆盖整个 N（被单 CTA 上限 ~512 × cluster 8 = 4096 卡住），所以只适用于 N ≤ 4096 的层。

**这就是 3H 的来源**：只要 norm 不单独产生写回，流量就少一截。

---

### 8. 收尾：验证清单

正确性：
- [ ] 对照独立 FP64 参考检查 norm≤2 输入 dtype ULP，残差逐位一致（注意 eps、Gemma 与舍入位置）
- [ ] `H % 8 != 0`、非连续 stride、`T = 0` 的边界
- [ ] `input` 与 `residual` 指针相同或其他重叠存储时明确拒绝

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

### 参考

- vLLM `csrc/layernorm_kernels.cu`（`fused_add_rms_norm_kernel` 的完整实现与 block size 策略）：https://raw.githubusercontent.com/vllm-project/vllm/main/csrc/layernorm_kernels.cu
- vLLM 融合 pass 文档（`fuse_allreduce_rms` 5–20%、`fuse_norm_quant`）：https://docs.vllm.tw/en/latest/design/fusions/
- FlashInfer norm API（`fused_add_rmsnorm_quant` / `fused_add_rmsnorm_fp8_block_quant`）：https://docs.flashinfer.ai/api/norm.html
- FlashInfer `norm/__init__.py`（1×128 block scale 的 TMA 对齐布局说明）：https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/norm/__init__.py
- TensorRT-LLM `rms_norm.py`（warp-specialized 阈值 `_WS_M_THRESHOLD = 4096`）：https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/modules/rms_norm.py
- TensorRT-LLM `rms_norm_fuse_residual.py`（CUDA Tile 版双趟实现）：https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/93cb6518b6d6dbd6095748189e626db731f44545/tensorrt_llm/_torch/cuda_tile_kernels/rms_norm_fuse_residual.py
- PyTorch, "Towards Free Normalization: Fusing Normalization into GEMM and Attention Kernels"：https://pytorch.org/blog/towards-free-normalization-fusing-normalization-into-gemm-and-attention-kernels/
- FlashNorm（arXiv 2407.09577）：https://arxiv.org/abs/2407.09577
- vLLM allreduce+rms fusion 源码说明：https://docs.vllm.ai/en/v0.16.0/api/vllm/compilation/passes/fusion/allreduce_rms_fusion/
