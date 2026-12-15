# FlashAttention 验收状态

21个独立阶段已实现，逐阶段ANALYSIS/COVERAGE/IMPLEMENTATION已生成。全部SM89阶段有实际运行记录；SM90/SM100专属路径仅交叉编译，明确未实机验证。

验收证据：
- 自写基础五阶段各72条记录，含unsupported共享容量；SM80 Tensor20条。
- 寄存器P直接MMA与寄存器P+cp.async双缓冲各56条；70条空/长KV/tail边界；完整8192x8192 D128单头causal两个dtype共14条全输出正确性与计时。
- FP8双侧Hadamard/布局配方18条cos>=.999，辅助变换12条计时；真实逐行scale到WGMMA接口SM90a编译。
- 软件exp/LPT64条，重新拟合设备最大相对误差7.4879e-5；调度head swizzle120组双射验证。
- backward atomic/pairkeys/deterministic36条FP64 autograd；split-K20条独立确定性计时。
- 基础、backward和高级Tensor/寄存器P/FP8/poly/打包三组四项sanitizer全部零错误、零警告。
- Hopper四runner，Blackwell TMEM、组合exp/correction/LPT、native2SM与regular MHA adapter、cluster backward均编译通过。保留编译日志、机器码摘要和目标硬件验证入口verify_arch.sh。

最后版本已回归，生成21阶段文档。即将执行完整远程->本地同步与SHA256；其记录由根目录sync_operator脚本生成。完成后进入最后FP8 GEMM算子。不要调用子代理，串行。
