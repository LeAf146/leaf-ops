# FlashAttention 实现与复现

原始调研README保留。21个独立step保存阶段源码、共享依赖和ANALYSIS，优化项逐条映射见COVERAGE。NVIDIA CUTLASS4.2.0参考实现以源码固定保存在vendor；来源与BSD许可证见vendor/SOURCE。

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
flock -x /tmp/cuda_ops_gpu.lock python validation.py --bench
flock -x /tmp/cuda_ops_gpu.lock python validate_tensor.py
flock -x /tmp/cuda_ops_gpu.lock python validate_register_p.py
flock -x /tmp/cuda_ops_gpu.lock python validate_register_p.py --stage step4d_register_p_async
flock -x /tmp/cuda_ops_gpu.lock python validate_edges.py
flock -x /tmp/cuda_ops_gpu.lock python validate_full8192.py
flock -x /tmp/cuda_ops_gpu.lock python validate_fp8_recipe.py
flock -x /tmp/cuda_ops_gpu.lock python validate_partial_exp.py
flock -x /tmp/cuda_ops_gpu.lock python validate_backward.py
flock -x /tmp/cuda_ops_gpu.lock python benchmark_splitk.py
python validate_scheduler.py
bash verify_arch.sh
python document_results.py
```

SM90/SM100专属库必须由CUDA12.9按对应架构编译；verify_arch.sh在4090明确打印未执行，不能据此标记目标硬件正确。step7d packing-sm89.so独立构建命令见其ANALYSIS，普通MHA嵌入数学在4090可验证。

## 实测和推荐

8192×8192、D128、单头causal，BF16中位数：朴素19.567ms；SIMT online33.359ms（负收益）；cp.async11.313ms；fast/conditional11.005ms；CUTLASS Tensor0.599ms；直接全局读取寄存器P8.973ms；寄存器P+双缓冲1.192ms。原始样本和误差保留。5次一般预热/10样本，大8192为3次预热/5样本，事件位于CUDA Graph内。热缓存kernel链计时不代表模型端到端速度。

当前4090对支持的常规形状推荐step4b；需要bottom-right M>N或特殊varlen/输出语义时用已验证自写寄存器/通用路径，显式检查约束。自写4d虽比4c明显快，仍慢于成熟CUTLASS，不将最后阶段自动认作最优。Hopper/Blackwell只报告编译状态，不排名性能。不同shape选择依据完整原始结果，不以论文TFLOPS代替本机。

四项sanitizer覆盖普通、backward、SM80 Tensor、寄存器P双缓冲、FP8布局/旋转、软件exp和2SM打包，均保留日志。ncu硬件计数器被宿主机ERR_NVGPUCTRPERM限制；不能实测DRAM/MUFU/利用率，因此只列理论机制和实际Event耗时。

## 调研纠正

仅旋转Q不会保持QK。本项目Q/K同正交变换，V不变，输出无需反旋转。教程中“decode N1”应按Q长度理解。所谓90% rescale节省、相对厂商库的倍数与峰值利用率均为外部资料，不作为本项目已证实结论。硬件专属未实机验证和局限性在每阶段明确记载。
