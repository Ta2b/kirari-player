#!/usr/bin/env python3
"""CPU evidence only: tool availability, true CUDA pool -> Clang/NVVM IR, SPIR-V target refusal."""

import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/'research_notes/Automatisation du portage Kirari/translation-probe/pool.cu'
OUT=HERE/'cpu-v1'
resource.setrlimit(resource.RLIMIT_CORE,(0,0))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run(argv,name,timeout=45):
    cmd=list(map(str,argv));p=subprocess.run(cmd,cwd=OUT,capture_output=True,text=True,timeout=timeout)
    (OUT/(name+'.log')).write_text(p.stdout+'\n'+p.stderr)
    return {'cmd':cmd,'exit':p.returncode,'log':name+'.log'}

def main():
    assert not OUT.exists();OUT.mkdir()
    assert sha(SRC)=='a53e769a276fc5268843bf14404a59e0b99ef5af8c1dee9fe5545c73c283f855'
    source=OUT/'pool.cu';source.write_text('#include <cuda_fp16.h>\n'+SRC.read_text())
    facts={'scope':'CPU only; no GPU and no Polygeist build',
           'source_sha256':sha(SRC),'closed_cuda_sha256':sha(source),
           'tools':{x:shutil.which(x) for x in ('cgeist','polygeist-opt','mlir-opt','mlir-translate','clang++','llc','spirv-val')},
           'polygeist_main_sha':'77c04bb2a7a2406ca9480bcc9e729b07d2c8d077','steps':{}}
    clang=shutil.which('clang++');flags=['-x','cuda','--cuda-device-only','--cuda-gpu-arch=sm_89','--cuda-path=/opt/cuda',
                      '-nocudalib','--no-cuda-version-check','-O2','-S','-emit-llvm']
    nv=OUT/'pool.nvvm.ll';facts['steps']['cuda_to_nvvm']=run([clang,*flags,source,'-o',nv],'cuda-to-nvvm')
    if nv.is_file():
        facts['nvvm_sha256']=sha(nv)
        # This is intentionally a different path, not MLIR and not a Vulkan conversion proof.
        target=OUT/'pool-direct-spirv.spv'
        facts['steps']['nvvm_retarget_probe']=run(['llc','-mtriple=spirv64-unknown-unknown','-filetype=obj',nv,'-o',target],'nvvm-retarget')
        if target.is_file() and target.stat().st_size>0:
            facts['steps']['vulkan_validate']=run(['spirv-val','--target-env','vulkan1.2',target],'vulkan-validate')
            facts['steps']['disassemble']=run(['spirv-dis',target],'spirv-dis')
    # Test the only local packaged CLI exposing MLIR infrastructure, without claiming it is cgeist.
    sys.path.insert(0,str(ROOT/'reports/portabilite-kirari-20261130/iree-burn'))
    from run_iree import NATIVE,unpack
    prefix=ROOT/'reports/portabilite-kirari-20261130/iree-custom-c64/cpu-v1/tool'
    fd=unpack('compiler',prefix)
    try:
        cmd=[str(prefix/NATIVE/'iree-opt'),'--help-hidden'];p=subprocess.run(cmd,capture_output=True,text=True,timeout=25)
        keys=[line.strip() for line in (p.stdout+'\n'+p.stderr).splitlines() if any(k in line for k in ('gpu-to-spirv','gpu-kernel-outlining','spirv-lower-abi','spirv-update-vce','convert-gpu-to','spirv-serialize','llvm-to-spirv'))]
        (OUT/'iree-opt-mlir-passes.log').write_text('\n'.join(keys)+'\n')
        facts['iree_opt_mlir_passes']={'exit':p.returncode,'matching_lines':keys}
    finally:os.close(fd)
    (OUT/'receipt.json').write_text(json.dumps(facts,indent=2)+'\n');print(json.dumps(facts,indent=2))

if __name__=='__main__':main()
