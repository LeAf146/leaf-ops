# 生成整合部分软件 exp2 与调度优化的 Blackwell attention 本地源码和运行程序。
from pathlib import Path
ROOT=Path(__file__).resolve().parent
stage=ROOT/'step7e_blackwell_integrated';stage.mkdir(exist_ok=True)
source=ROOT/'vendor/cutlass-examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp'
text=source.read_text()
# Keep the pinned vendor source untouched; modifications live in this stage.
text=text.replace('struct Sm100FmhaFwdMainloopTmaWarpspecialized {','struct Sm100FmhaFwdMainloopIntegrated {',1)
start='using namespace cute;\n'
addition='''using namespace cute;
// Project-local partial software exp, applied to 25% of softmax values.
CUTLASS_DEVICE float project_exp2_cubic(float x) {
  if (x <= -126.f) return 0.f;
  if (x >= 127.f) return INFINITY;
  float n = nearbyintf(x), f = x - n;
  float p = fmaf(f, fmaf(f, fmaf(f, .05517177488f, .2426113822f), .6932609703f), .9999280254f);
  return __int_as_float((int(n) + 127) << 23) * p;
}
CUTLASS_DEVICE float project_exp2_partial(float x, int logical_element) {
  return ((logical_element + int(threadIdx.x & 31)) & 3) == 0
      ? project_exp2_cubic(x) : ::exp2f(x);
}
'''
assert start in text;text=text.replace(start,addition,1)
old='''      tTMEM_LOADrS(i+0) = ::exp2f(tTMEM_LOADrS(i+0));
      tTMEM_LOADrS(i+1) = ::exp2f(tTMEM_LOADrS(i+1));'''
new='''      tTMEM_LOADrS(i+0) = project_exp2_partial(tTMEM_LOADrS(i+0), i);
      tTMEM_LOADrS(i+1) = project_exp2_partial(tTMEM_LOADrS(i+1), i+1);'''
assert old in text;text=text.replace(old,new,1)
for slot in ('O0','O1'):
    old=f'      correction_rescale(scale, uint32_t(TmemAllocation::{slot}));'
    new=f'''      // TMEM transfers are warp collective. Skip only when every lane's
      // row maximum is unchanged; otherwise scale=1 lanes are harmless.
      if (!__all_sync(0xffffffffu, scale == 1.0f))
        correction_rescale(scale, uint32_t(TmemAllocation::{slot}));'''
    assert old in text;text=text.replace(old,new,1)
(stage/'integrated_mainloop.hpp').write_text(text)
# Project-local reverse-Q scheduler: a head group remains adjacent for L2,
# batch is outermost, and longer causal loops launch before short ones.
scheduler=(ROOT/'vendor/cutlass-examples/77_blackwell_fmha/kernel/fmha_tile_scheduler.hpp').read_text()
scheduler=scheduler.replace('PersistentTileScheduler','LptPersistentTileScheduler')
scheduler=scheduler.replace('    return make_coord(m_block, _0{}, make_coord(bidh, bidb));',
'''    int m_tiles = params.divmod_m_block.divisor;
    int group_start = (bidh / 8) * 8;
    int group_width = cute::min(8, params.divmod_h.divisor - group_start);
    bidh = group_start + (bidh - group_start + (m_block & 7)) % group_width;
    return make_coord(m_tiles - 1 - m_block, _0{}, make_coord(bidh, bidb));''',1)
scheduler=scheduler.replace('    params.divmod_m_block(block_decode, m_block, block_decode);\n    params.divmod_b(block_decode, bidb, block_decode);\n    params.divmod_h(block_decode, bidh, block_decode);',
'''    // Heads are adjacent; Q length descends; batches remain outermost.
    params.divmod_h(block_decode, bidh, block_decode);
    params.divmod_m_block(block_decode, m_block, block_decode);
    params.divmod_b(block_decode, bidb, block_decode);''',1)
# Avoid redeclaring the ordinary IndividualTileScheduler included by the runner.
scheduler=scheduler.replace('IndividualTileScheduler','ProjectIndividualTileScheduler')
(stage/'lpt_scheduler.hpp').write_text(scheduler)
src=(ROOT/'vendor/cutlass-examples/77_blackwell_fmha/77_blackwell_fmha.cu').read_text()
prefix=src[:src.index('template<class Mask>\nvoid run_fwd_128')]
for directory in ('collective','device','kernel','reference'):
    prefix=prefix.replace(f'#include "{directory}/',f'#include "../vendor/cutlass-examples/77_blackwell_fmha/{directory}/')
prefix=prefix.replace('#include "../vendor/cutlass-examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp"','#include "integrated_mainloop.hpp"\n#include "lpt_scheduler.hpp"')
prefix=prefix.replace('cutlass::fmha::collective::Sm100FmhaFwdMainloopTmaWarpspecialized<','cutlass::fmha::collective::Sm100FmhaFwdMainloopIntegrated<')
prefix=prefix.replace('cutlass::fmha::kernel::PersistentTileScheduler','cutlass::fmha::kernel::LptPersistentTileScheduler')
main='''
#endif
int main(int argc, char const** argv) {
  cudaDeviceProp p{}; cudaGetDeviceProperties(&p, 0);
  if (p.major != 10) { std::cout << "NOT_EXECUTED: SM100 required\\n"; return 0; }
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  Options options; options.parse(argc, argv); options.d = 128;
  cutlass::KernelHardwareInfo hw; hw.device_id = 0; hw.sm_count = p.multiProcessorCount;
  auto execute = [&](auto mask) {
    if (options.varlen) {
      FwdRunner<true, Shape<_256,_128,_128>, void, decltype(mask), Option<Tag::kIsPersistent,true_type>> runner;
      auto result = runner.run(options, hw); print_result("SM100 integrated exp/correction/LPT varlen", result, true); return result.passed ? 0 : 1;
    }
    FwdRunner<false, Shape<_256,_128,_128>, void, decltype(mask), Option<Tag::kIsPersistent,true_type>> runner;
    auto result = runner.run(options, hw); print_result("SM100 integrated exp/correction/LPT", result, true); return result.passed ? 0 : 1;
  };
  return options.causal ? execute(CausalMask<false>{}) : execute(NoMask{});
#else
  return 2;
#endif
}
'''
(stage/'runner.cu').write_text(prefix+main)
print('INTEGRATED_BLACKWELL_GENERATED')
