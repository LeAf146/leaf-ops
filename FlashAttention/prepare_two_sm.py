# 从固定版本 CUTLASS MLA 示例生成 Blackwell 原生双 SM 阶段运行程序源码。
from pathlib import Path
root=Path(__file__).resolve().parent
source=(root/'vendor/cutlass-examples/77_blackwell_fmha/77_blackwell_mla.cu').read_text()
code=source[:source.index('void run_mla(')]
for subdir in ('collective','device','kernel','reference','common'):
    code=code.replace(f'#include "{subdir}/',f'#include "../vendor/cutlass-examples/77_blackwell_fmha/{subdir}/')
code='#define FP16 1\n'+code
code+='\n#endif\nint main(int argc,char const**argv){cudaDeviceProp p{};cudaGetDeviceProperties(&p,0);if(p.major!=10){std::cout<<"NOT_EXECUTED: SM100 2SM required\\n";return 0;}\n'
code+='#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)\nOptions options;options.parse(argc,argv);if(options.help){options.print_usage(std::cout);return 0;}cutlass::KernelHardwareInfo hw;hw.device_id=0;hw.sm_count=p.multiProcessorCount;Runner<Shape<_128,_128,Shape<_512,_64>>,IsPersistent<true>> runner;auto result=runner.run(options,hw);print_result("2CTA MLA native tcgen05",result,true);return result.passed?0:1;\n#else\nreturn 2;\n#endif\n}\n'
stage=root/'step7d_native_two_sm';stage.mkdir(exist_ok=True);(stage/'runner.cu').write_text(code)
print('NATIVE_2SM_RUNNER_GENERATED')
