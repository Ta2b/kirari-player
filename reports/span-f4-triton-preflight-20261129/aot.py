"""Compilation des trois étapes F4 SM89 hors GPU, CAP=8 lignes de tuiles."""
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from f4 import input_transform,phase_mma,output_transform

assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
OUT=Path(__file__).parent/'sm89'; OUT.mkdir(exist_ok=True)
target=GPUTarget('cuda',89,32)
cap=1920
shapes=[(input_transform,{'X':'*fp16','V':'*fp16','start':'i32','active':'i32'},
         {'W':960,'H':540,'CAP':cap,'BT':2,'BC':64}),
        (phase_mma,{'V':'*fp16','U':'*fp16','M':'*fp16','active':'i32'},
         {'CAP':cap,'BM':32,'BN':64}),
        (output_transform,{'M':'*fp16','B':'*fp32','Y':'*fp16','start':'i32','active':'i32'},
         {'W':960,'H':540,'CAP':cap,'BT':2,'BC':64,'RELU':True})]
rows={}
for fn,sig,constants in shapes:
    name=fn.__name__; print('compile',name,flush=True)
    try:
        signature={**sig,**{k:'constexpr' for k in constants}}
        attrs={(i,):[['tt.divisibility',16]] for i,k in enumerate(sig) if sig[k].startswith('*')}
        exe=triton.compile(ASTSource(fn,signature,constants,attrs),target=target,options={'num_warps':4,'num_stages':1})
        ptx=OUT/f'{name}.ptx'; ptx.write_text(exe.asm['ptx'])
        cubin=OUT/f'{name}.cubin'; cubin.write_bytes(exe.asm['cubin'])
        resources=subprocess.run(['/opt/cuda/bin/cuobjdump','--dump-resource-usage',str(cubin)],capture_output=True,text=True,check=True).stdout
        (OUT/f'{name}.resources').write_text(resources)
        sass=subprocess.run(['/opt/cuda/bin/cuobjdump','--dump-sass',str(cubin)],capture_output=True,text=True,check=True).stdout
        lines=re.findall(r'REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',resources)
        registers,stack,static_shared,local=map(int,lines[0])
        rows[name]={'regs':registers,'stack':stack,'shared_static':static_shared,'shared_dynamic':exe.metadata.shared,'local':local,
                   'hmma':len(re.findall(r'\bHMMA\.[\w.]+\b',sass)),
                   'hmma_types':sorted(set(re.findall(r'\bHMMA\.[\w.]+\b',sass))),
                   'bar_sync_ptx':len(re.findall(r'\bbar\.sync\b',exe.asm['ptx'])),
                   'cubin_sha':hashlib.sha256(cubin.read_bytes()).hexdigest(),
                   'global_scratch':exe.metadata.global_scratch_size,'profile_scratch':exe.metadata.profile_scratch_size}
        print(name,rows[name],flush=True)
    except Exception as exc:
        rows[name]={'error':repr(exc)}; print(name,'ERROR',repr(exc),flush=True)
    (OUT/'report.json').write_text(json.dumps(rows,indent=2)+'\n')
