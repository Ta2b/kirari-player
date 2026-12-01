#!/usr/bin/env python3
"""CPU experiment on hand-lowered GPU MLIR. Explicitly not a CUDA translator."""

import json
import os
from pathlib import Path
import subprocess
import sys

from probe import HERE, ROOT, sha

OUT=HERE/'mlir-cpu-v1'

def main():
    assert not OUT.exists();OUT.mkdir()
    sys.path.insert(0,str(ROOT/'reports/portabilite-kirari-20261130/iree-burn'))
    from run_iree import NATIVE,unpack
    prefix=ROOT/'reports/portabilite-kirari-20261130/iree-custom-c64/cpu-v1/tool'
    fd=unpack('compiler',prefix)
    try:
        opt=prefix/NATIVE/'iree-opt'
        source=HERE/'pool_gpu_dialect.mlir'
        first=OUT/'pool.spirv-dialect.mlir'
        command=[str(opt),str(source),'--convert-gpu-to-spirv','--spirv-lower-abi-attrs','-o',str(first)]
        p=subprocess.run(command,capture_output=True,text=True,timeout=45)
        (OUT/'lower.log').write_text(p.stdout+'\n'+p.stderr)
        help_=subprocess.run([opt,'--help-hidden'],capture_output=True,text=True,timeout=25)
        relevant=[x.strip() for x in help_.stdout.splitlines() if ('serializ' in x.lower() or 'spirv-' in x.lower()) and ('spirv' in x.lower() or 'gpu' in x.lower())]
        (OUT/'serialize-passes.log').write_text('\n'.join(relevant)+'\n')
        receipt={'scope':'manual GPU dialect from real pool contract, static H17 W31, no CUDA-to-MLIR or GPU',
                 'source_cuda_sha256':'a53e769a276fc5268843bf14404a59e0b99ef5af8c1dee9fe5545c73c283f855',
                 'source_mlir_sha256':sha(source),'cmd':command,'exit':p.returncode}
        if first.is_file():
            text=first.read_text();receipt.update(spirv_dialect_sha256=sha(first),
                logical_shader_module='spirv.module' in text and 'Logical GLSL450' in text,
                entry_point='spirv.EntryPoint' in text,has_storage_buffer='StorageBuffer' in text)
        (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
        return p.returncode
    finally:os.close(fd)

if __name__=='__main__':sys.exit(main())
