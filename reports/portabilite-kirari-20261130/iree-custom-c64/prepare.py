#!/usr/bin/env python3
"""CPU-only exact foreign SPIR-V executable proof on IREE 3.14.0, no GPU APIs."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'iree-burn'))
from run_iree import NATIVE, unpack

STOCK=ROOT/'build/zml/mesures/portabilite-c64/slang-span/paquet'
HIST=Path('/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build')
ACT=HIST/'span-zml.caeXaa/mesure-f2-gemm/activations.f16'
RAW=ACT.with_name('poids.bin')
ORACLE=HIST/'nvidia-specialise/reference-c64/sorties/cuda-direct-960x540.f16'
OUT=HERE/'cpu-v2'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(cmd,log,timeout=60):
    with log.open('x') as out:
        out.write(shlex.join(map(str,cmd))+'\n');out.flush()
        p=subprocess.run(cmd,cwd=OUT,stdout=out,stderr=subprocess.STDOUT,timeout=timeout)
    return p.returncode

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def extract_target(text):
    marker='#hal.executable.target<"vulkan-spirv"'
    start=text.index(marker);i=text.index('<',start);depth=0;quoted=False;escaped=False
    for j in range(i,len(text)):
        c=text[j]
        if quoted:
            if escaped:escaped=False
            elif c=='\\':escaped=True
            elif c=='"':quoted=False
        elif c=='"':quoted=True
        elif c=='<':depth+=1
        elif c=='>':
            depth-=1
            if depth==0:return '#spirv_target = '+text[start:j+1]
    raise RuntimeError('unbalanced target attribute')

def main():
    need(not OUT.exists(),'fresh CPU output');OUT.mkdir()
    fixtures={ACT:'73e0b627fa0aae94e26940d29f4dad03663ef4a636a8afb8f366f238c1d420ce',
              RAW:'05c5053b3fe281a9de9ceb6092df6bc5b42e7c38050a4426ef64a736eae7a223',
              ORACLE:'3a342492aec5e9ed3f34f0b7b3f2364bc4a5d9b4362c9b10871f32507238f85f',
              STOCK/'relu.spv':'d45a9807c3eebccab7ed9cee07e2953e3349f9c16fae5e78077ba1d9d6df7076',
              STOCK/'w1.bin':'cfb1f04f8ad3cdd9c530369a2ab5f8bb6a7ec56cfeb9e8a49df204166234c0be',
              STOCK/'b1.bin':'f7aef4a277db43a3f7bd106b04835e95b9c01e868750f04cf8460df75e68bfcd'}
    for p,want in fixtures.items():need(sha(p)==want,f'SHA {p}')
    # Verify the exact input KRSC-to-K16N16 reordering used by the archived shader.
    import numpy as np
    raw=RAW.read_bytes();weights=np.frombuffer(raw[:-256],dtype='<u2').reshape(4,16,9,4,16)
    need(weights.transpose(2,3,0,4,1).tobytes()==(STOCK/'w1.bin').read_bytes() and raw[-256:]==(STOCK/'b1.bin').read_bytes(),'packed actual C1 weights/bias')
    spv=OUT/'halo.spv';shutil.copy2(STOCK/'relu.spv',spv)
    need(run(['spirv-val','--target-env','vulkan1.2',spv],OUT/'spirv-val.log')==0,'shader validation')
    dis=subprocess.check_output(['spirv-dis',spv],text=True,timeout=10);(OUT/'halo.spvasm').write_text(dis)
    need('OpExecutionMode %main LocalSize 128 1 1' in dis and 'OpCooperativeMatrixMulAddKHR' in dis,'exact shape/kernel ISA')
    # Existing official wheel and bounded memfd. New prefix avoids touching old IREE unpack symlinks.
    prefix=HERE/'cpu-v1/tool';fd=unpack('compiler',prefix)
    need(fd is not None,'compiler memfd');compiler=prefix/NATIVE/'iree-compile'
    try:
        need(run([compiler,'--version'],OUT/'compiler-version.log')==0,'compiler version')
        flags=['--iree-hal-target-device=vulkan','--iree-vulkan-target=ada','--iree-vulkan-dispatch-abi=descriptors']
        stage=OUT/'target-probe.sources.mlir'
        need(run([compiler,HERE/'target_probe.mlir',*flags,'--compile-to=executable-sources','-o',stage],OUT/'target-probe.log')==0,'target probe')
        # Exact native Ada target selected through the ordinary compiler pipeline.
        text=stage.read_text();target=extract_target(text)
        # No need to rerun codegen for a raw SPIR-V object; give the selected target and exact 4-SSBO ABI.
        model=OUT/'c64.mlir'; model.write_text(target+'\n'+(HERE/'dispatch.inc.mlir').read_text())
        vmfb=OUT/'c64.vmfb'
        rc=run([compiler,model,*flags,'--iree-hal-executable-object-search-path='+str(OUT),'-o',vmfb],OUT/'compile.log',90)
        receipt={'scope':'CPU external SPIR-V compile only, no GPU or changed shader',
                 'source_reference':'https://github.com/iree-org/iree/blob/5332c68297a68fafd596277d7686f91009ebf1cb/samples/custom_dispatch/vulkan/shaders/example.mlir',
                 'source_blob_sha':'f0e3ffb44c235b9c5961727fd737d2070463c9ca',
                 'fixtures':{str(p):sha(p) for p in fixtures},'raw_shader_sha256':sha(spv),'mlir_sha256':sha(model),
                 'compiler_exit':rc,'target_attr':target,'gpu_executed':False}
        if rc==0:
            binary=vmfb.read_bytes();needle=spv.read_bytes()
            receipt.update(vmfb_sha256=sha(vmfb),vmfb_bytes=len(binary),shader_exact_occurrences=binary.count(needle))
            need(binary.count(needle)==1,'foreign shader bytes not exactly embedded once')
        (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps({k:v for k,v in receipt.items() if k not in ('fixtures','target_attr')},indent=2))
        return rc
    finally:os.close(fd)

if __name__=='__main__':sys.exit(main())
