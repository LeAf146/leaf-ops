# AddRMSNorm 最终验收状态

已完成12个独立阶段：step0、1、2、3、4a/b/c/d/e、5、6、7。全部源码与对应逐阶段分析、构建方法在本目录，测试代码与原始结果在 [tests/AddRMSNorm](../tests/AddRMSNorm/README.md)。

最终代码已重建通过；普通阶段FP16/BF16共432组精度/布局记录，另验证Gemma、空M、别名拒绝、跨独立batch确定性和padding。所有普通阶段完整M={1,32,1024,8192,65536}×H={2048,4096,7168}×FP16/BF16计时；量化36组精度与30组计时；folded GEMM32组精度与16组计时；无屏障outplace已验证。纯CUDA驱动memcheck/racecheck/synccheck/initcheck报告零错误。最后API变更是host端参数检查，内核与已运行sanitizer版本一致。

step5真实TMA load/store+两stage full/empty mbarrier流水已CUDA12.9 SM90a交叉编译；SASS包含UTMALDG/UTMASTG。仅编译，RTX4090未运行，Hopper实机入口 [validate_tma.py](../tests/AddRMSNorm/validate_tma.py)。

默认dispatch选择step3；量化链按需显式用step6；寄存器/warp/SIMT或WMMA融合负收益如实保留。COVERAGE和IMPLEMENTATION包含数值契约、教程纠正、测量方法与硬件限制。

完整远程->本地同步及SHA256核验由根目录同步脚本记录。其他算子尚未完成，不将本算子完成解释为整体目标完成。继续串行，不调用子代理。
