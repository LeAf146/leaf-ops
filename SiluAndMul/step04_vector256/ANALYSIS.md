# step04_vector256 优化分析

上一步瓶颈：128bit每条指令元素数有限。

改动与原理：CUDA12.9内联PTX ld/st.global.v8.b32，16个16bit元素一次访问。

条件与限制：SM100a编译通过，SASS有LDG.E.ENL2.256/STG.E.ENL2.256；当前4090不运行。要求SM100、M>128、32B指针和stride对齐、d%16=0。不静默回退。

## 复现

```bash
cd /root/cuda_ops/SiluAndMul
source /root/cuda_ops/env.sh
bash build.sh step04_vector256
flock -x /tmp/cuda_ops_gpu.lock python ../tests/SiluAndMul/validate_sm100.py  # 仅SM100运行
```

状态：已实现、已编译；SM100a专属，4090未运行，性能与正确性待目标硬件验证。
