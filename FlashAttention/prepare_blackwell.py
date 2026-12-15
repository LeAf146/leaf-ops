# 从固定版本 CUTLASS 示例生成 Blackwell TMEM attention 阶段的运行程序源码。
from pathlib import Path
ROOT=Path(__file__).resolve().parent
src=(ROOT/'vendor/cutlass-examples/77_blackwell_fmha/77_blackwell_fmha.cu').read_text()
prefix=src[:src.index('template<class Mask>\nvoid run_fwd_128')]
prefix=prefix.replace('#include "collective/','#include "../vendor/cutlass-examples/77_blackwell_fmha/collective/').replace('#include "device/','#include "../vendor/cutlass-examples/77_blackwell_fmha/device/').replace('#include "kernel/','#include "../vendor/cutlass-examples/77_blackwell_fmha/kernel/').replace('#include "reference/','#include "../vendor/cutlass-examples/77_blackwell_fmha/reference/')
folder=ROOT/'step7a_blackwell_tmem';folder.mkdir(exist_ok=True)
code=prefix+'\n#endif\nint main(int argc,char const**argv){\ncudaDeviceProp p{};cudaGetDeviceProperties(&p,0);if(p.major!=10){std::cout<<"NOT_EXECUTED: SM100 required\\n";return 0;}\n#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)\nOptions o;o.parse(argc,argv);o.d=128;cutlass::KernelHardwareInfo hw;hw.device_id=0;hw.sm_count=p.multiProcessorCount;\n'
code+='auto execute=[&](auto mask){FwdRunner<false,Shape<_256,_128,_128>,void,decltype(mask),Option<Tag::kIsPersistent,true_type>> runner;auto result=runner.run(o,hw);print_result("SM100 TMEM correction",result,true);return result.passed?0:1;};\n'
code+='return o.causal?execute(CausalMask<false>{}):execute(NoMask{});\n#else\nreturn 2;\n#endif\n}\n'
(folder/'runner.cu').write_text(code)
print('BLACKWELL_FIXED_RUNNER_GENERATED')
