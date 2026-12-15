"""Create fixed architecture runners without instantiating every sample tile."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
base=ROOT/'vendor/cutlass-examples/88_hopper_fmha/88_hopper_fmha.cu'
source=base.read_text();prefix=source[:source.index('using KernelTma =')]
# Prefix opens CUTLASS_ARCH_MMA_SM90_SUPPORTED; close it before a guarded main.
for name,tile,policy,fp8 in (
 ('step5a_hopper_tma','Shape<_64,_128,_64>','cutlass::gemm::KernelTma',False),
 ('step5b_hopper_cooperative','Shape<_128,_128,_128>','cutlass::gemm::KernelTmaWarpSpecializedCooperative',False),
 ('step5c_hopper_pingpong','Shape<_128,_128,_128>','cutlass::gemm::KernelTmaWarpSpecializedPingpong',False),
 ('step6_hopper_fp8','Shape<_128,_128,_128>','cutlass::gemm::KernelTmaWarpSpecializedPingpong',True),
):
    folder=ROOT/name;folder.mkdir(exist_ok=True)
    code=prefix.replace('#include "collective/','#include "../vendor/cutlass-examples/88_hopper_fmha/collective/').replace('#include "device/','#include "../vendor/cutlass-examples/88_hopper_fmha/device/').replace('#include "kernel/','#include "../vendor/cutlass-examples/88_hopper_fmha/kernel/').replace('#include "reference/','#include "../vendor/cutlass-examples/88_hopper_fmha/reference/')
    if fp8:code='#define FP8\n'+code
    code+='\n#endif\nint main(int argc,char const** argv){\n'
    code+='cudaDeviceProp p{};cudaGetDeviceProperties(&p,0);if(p.major!=9){std::cout<<"NOT_EXECUTED: SM90 required\\n";return 0;}\n'
    code+='#if defined(CUTLASS_ARCH_MMA_SM90_SUPPORTED)\nOptions o;o.parse(argc,argv);if(o.help){o.print_usage(std::cout);return 0;}\n'
    code+=f'o.d={64 if "tma" in name else 128};cutlass::KernelHardwareInfo hw;hw.device_id=0;hw.sm_count=p.multiProcessorCount;\n'
    code+=f'auto execute=[&](auto fusion){{FwdRunner<{tile},{policy},decltype(fusion)> runner;auto result=runner.run(o,hw);print_result("{name}",result,true);return result.passed?0:1;}};\n'
    code+='return o.causal?execute(CausalFusion{}):execute(DefaultFusion{});\n#else\nreturn 2;\n#endif\n}\n'
    (folder/'runner.cu').write_text(code)
print('HOPPER_FIXED_RUNNERS_GENERATED')
