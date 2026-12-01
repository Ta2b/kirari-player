"""Compilation Triton explicite SM89 hors pilote ; pas de lancement CUDA."""
from pathlib import Path
import json
import os
import re
import subprocess
import sys

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

assert os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'GPU doit rester masqué'
ROOT=Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
SCRIPT=ROOT/'tools/bench/kernel_portable/triton_tfix'
sys.path.insert(0,str(SCRIPT))
from head import fused_head
from bench_head import TILES,digest

OUT=Path(__file__).parent/'aot-sm89'
OUT.mkdir(exist_ok=True)
target=GPUTarget('cuda',89,32)
sig={k:('*fp16' if k in ('X','Full','Shared','Other','W2','Y') else '*fp32')
     for k in fused_head.arg_names[:10]}
attrs={(i,):[['tt.divisibility',16]] for i in range(10)}
report_path=OUT/'report.json'
report=json.loads(report_path.read_text()) if '--small-share' in sys.argv and report_path.exists() else {}
tiles=((4,4,64,64,16,4),) if '--small-share' in sys.argv else TILES
for tx,ty,m1,m2,mo,warps in tiles:
    for share in ((True,) if '--small-share' in sys.argv else (False,True)):
        mode=f'{tx}x{ty}-'+('share' if share else 'full')
        print('start',mode,flush=True)
        constants=dict(H=270,W=480,TX=tx,TY=ty,M1=m1,M2=m2,MO=mo,SHARE=share,ALPHA=.2)
        signature={**sig,**{k:'constexpr' for k in constants}}
        try:
            exe=triton.compile(ASTSource(fused_head,signature,constants,attrs),target=target,
                               options={'num_warps':warps,'num_stages':1})
            ptx=OUT/f'{mode}.ptx'; ptx.write_text(exe.asm['ptx'])
            cubin=OUT/f'{mode}.cubin'; cubin.write_bytes(exe.asm['cubin'])
            resources=subprocess.run(['/opt/cuda/bin/cuobjdump','--dump-resource-usage',str(cubin)],
                                     capture_output=True,text=True,check=True).stdout
            sass=subprocess.run(['/opt/cuda/bin/cuobjdump','--dump-sass',str(cubin)],
                                capture_output=True,text=True,check=True).stdout
            mma=len(re.findall(r'\bHMMA\.[\w.]+\b',sass))
            reg_stack_shared_local=re.findall(r'REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',resources)
            assert len(reg_stack_shared_local)==1
            registers,stack,shared_static,local=map(int,reg_stack_shared_local[0])
            (OUT/f'{mode}.resources').write_text(resources)
            report[mode]={'registers':registers,'static_shared':shared_static,'metadata_shared':exe.metadata.shared,
                          'stack':stack,'local':local,'hmma_instructions':mma,'cubin_sha':digest(cubin),
                          'no_stack_local':not(stack or local),'compiler_arch':89,'num_warps':warps}
            print(mode,report[mode],flush=True)
        except Exception as exc:
            report[mode]={'error':repr(exc)}
            print('ERROR',mode,repr(exc),flush=True)
        (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
