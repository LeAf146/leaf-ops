"""Retain compact instruction evidence and the actual toolchain inventory."""
from pathlib import Path
import subprocess,json,hashlib,os
TEST_ROOT=Path(__file__).resolve().parent;root=TEST_ROOT.parents[1]/'w8a8_block_fp8_matmul';RESULTS=TEST_ROOT/'results';RESULTS.mkdir(exist_ok=True);result={}
for stage,binary in [('step10_hopper_tma_wgmma','runner'),('step11_blackwell_groupwise','runner'),('step12_blackwell_mxfp8','runner'),('step13_blackwell_nvfp4','runner'),('step14_nvfp4_twolevel_native','operator.so'),('step18_hopper_four_tma','runner'),('step01_fp8_tensor','build/libgemm.so'),('step09_async_pipeline','build/libgemm.so')]:
    path=root/stage/binary;text=subprocess.run(['cuobjdump','--dump-sass',str(path)],text=True,capture_output=True,check=True).stdout
    patterns={'tma':['UTMALDG','UTMASTG'],'wgmma':['HGMMA','QGMMA'],'tcgen05':['UTMMA','UTCBAR','UTCQMMA','TCGEN'],'tmem':['UTCLD','UTCST'],'utccp':['UTCCP'],'tensor':['HMMA','QMMA'],'async_copy':['LDGSTS']}
    evidence={}
    for name,keys in patterns.items():
        lines=[s.strip() for s in text.splitlines() if any(key in s for key in keys)];evidence[name]={'count':len(lines),'examples':lines[:4]}
    result[stage]={'path':str(path.relative_to(root)),'size':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'instructions':evidence,'status':'COMPILED_NOT_TARGET_GPU_EXECUTED' if stage.startswith(('step10','step11','step12','step13','step14','step18')) else 'SM89_EXECUTED'}
(RESULTS/'instruction-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
version={}
for key,cmd in {'gpu':['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],'nvcc':['nvcc','--version'],'nvcc12_9':[os.environ['CUDACXX_12_9'],'--version'],'python':['python','--version'],'sanitizer':['compute-sanitizer','--version']}.items():
    p=subprocess.run(cmd,text=True,capture_output=True);version[key]={'returncode':p.returncode,'text':p.stdout+p.stderr}
(RESULTS/'environment.json').write_text(json.dumps(version,indent=2)+'\n')
print('INSTRUCTION_AND_ENV_EVIDENCE',len(result))
