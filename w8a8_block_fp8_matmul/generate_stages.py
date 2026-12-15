# 生成 FP8 GEMM 前六个阶段的入口源码、配置与初始分析文档。
from pathlib import Path
root=Path(__file__).resolve().parent
stages=[
('step00_dequant_bf16',0,2,'反量化基线','完整反量化 A/B 至 BF16 后使用 cuBLAS BF16 GEMM；额外缓冲区是基线的真实成本。'),
('step01_fp8_tensor',1,0,'FP8 per-tensor','使用 mma.sync.m16n8k32 FP8 Tensor Core；整个 K 累加后在 epilogue 乘两个 tensor scales。'),
('step02_token_channel',2,1,'per-token / per-channel','A 每行、B 每输出通道独立 scale；scale 与 K 无关，直接在 MMA epilogue 乘外积，不产生反量化中间张量。'),
('step03_block_promotion',3,2,'128K promotion','A 1x128、B 128x128 scale；每四条 K32 MMA 后将 partial accumulator 乘对应 block scales 再 FMA 至最终 FP32 累加器。A scale 为 [Kgroups,Mpad]，B scale 为 [Kgroups,Nblockpad]。'),
('step04_persistent',4,2,'持久化 tile','固定最多 2 CTA/SM，CTA 循环处理 16x32 输出 tile；保持 128K promotion。持久化不保证收益，必须保留实测。'),
('step05_l2_swizzle',5,2,'L2 swizzle','8 个 M tile 为一组，优先复用同一 B tile；在 persistent 模式减少 CTA 调度，尾部分组按实际行数解码。'),
]
for name,variant,mode,title,desc in stages:
 p=root/name;p.mkdir(exist_ok=True)
 (p/'kernel.cu').write_text(f'// {title}\n#define STAGE_VARIANT {variant}\n#include "../common/api.cu"\n')
 (p/'config.json').write_text(__import__('json').dumps({'variant':variant,'mode':mode},indent=2)+'\n')
 (p/'ANALYSIS.md').write_text(f'''# {title}\n\n{desc}\n\nSM89 上真实运行。C[M,N] = A[M,K] @ B[N,K]^T。输入 FP8 E4M3；累加 FP32；输出 BF16。K padding 至128、N padding 至32，越界输入为零；输出有效区域 predicated stores。\n\n构建与运行：\n```bash\ncd /root/cuda_ops/w8a8_block_fp8_matmul\nbash build.sh {name}\nflock -x /tmp/cuda_ops_gpu.lock python ../tests/w8a8_block_fp8_matmul/validation.py --stage {name}\n```\n\n运行后 `../tests/w8a8_block_fp8_matmul/results/{name}-validation.json` 保存逐形状正确性与 CUDA Event kernel 时间。计时为已量化输入的 GEMM（基线包含反量化），量化成本单独分析。最终推荐依据实测，而不预设后续阶段更快。原生 mma.sync 的寄存器装载按 PTX m16n8k32 布局展开；每个 warp 计算 16x8，CTA 4 warp。这里没有依赖通用 Torch matmul 充当优化实现。\n''',encoding='utf-8')
print('generated',len(stages),'stages')
