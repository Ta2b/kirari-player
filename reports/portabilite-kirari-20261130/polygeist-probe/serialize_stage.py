#!/usr/bin/env python3
"""Serialize hand-lowered SPIR-V dialect with IREE's existing Vulkan serializer; CPU only."""

import json
import os
from pathlib import Path
import subprocess
import sys

from probe import HERE, ROOT, sha

OUT=HERE/'serialize-cpu-v1'

def main():
    assert not OUT.exists();OUT.mkdir();dumps=OUT/'binaries';dumps.mkdir()
    original=HERE/'mlir-cpu-v1/pool.spirv-dialect.mlir';text=original.read_text()
    start=text.index('  spirv.module');end=text.index('  gpu.module',start)
    spirv=text[start:end].strip()
    # LowerABI inserts interface resources and the entry point; module serialization also
    # needs the VCE that is already declared on the original input target environment.
    assert spirv.startswith('spirv.module @__spv__pool_kernels Logical GLSL450 {')
    spirv=spirv.replace('Logical GLSL450 {','Logical GLSL450 requires #spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]> {',1)
    c64=ROOT/'reports/portabilite-kirari-20261130/iree-custom-c64/cpu-v2/c64.mlir'
    target=c64.read_text().splitlines()[0].split('#hal.executable.target',1)[1]
    body=f'''module @pool_serializer {{
  hal.executable @pool_ex {{
    hal.executable.variant public @vulkan_spirv_fb target({target}) {{
      hal.executable.export public @pool ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer>]>) count(%device: !hal.device) -> (index,index,index) {{
        %x = arith.constant 2 : index
        %y = arith.constant 2 : index
        %z = arith.constant 1 : index
        hal.return %x, %y, %z : index,index,index
      }}
      builtin.module {{
{spirv}
      }}
    }}
  }}
}}
'''
    mlir=OUT/'pool_hal_target.mlir';mlir.write_text(body)
    sys.path.insert(0,str(ROOT/'reports/portabilite-kirari-20261130/iree-burn'))
    from run_iree import NATIVE,unpack
    prefix=ROOT/'reports/portabilite-kirari-20261130/iree-custom-c64/cpu-v1/tool';fd=unpack('compiler',prefix)
    try:
        cc=prefix/NATIVE/'iree-compile';cmd=[str(cc),str(mlir),'--compile-from=executable-targets','--compile-to=hal',
           '--iree-hal-target-device=vulkan','--iree-vulkan-target=ada','--iree-vulkan-dispatch-abi=descriptors',
           '--iree-hal-link-executables=false','--iree-hal-dump-executable-binaries-to='+str(dumps),'-o',str(OUT/'pool_hal.mlir')]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
        (OUT/'compile.log').write_text(p.stdout+'\n'+p.stderr)
        r={'scope':'manual GPU MLIR→SPIR-V dialect→IREE Vulkan serializer; no CUDA frontend or GPU',
           'input_dialect_sha256':sha(original),'wrapper_sha256':sha(mlir),'command':cmd,'exit':p.returncode}
        files=[]
        for spv in dumps.glob('*.spv'):
            val=subprocess.run(['spirv-val','--target-env','vulkan1.2',spv],capture_output=True,text=True,timeout=10)
            (OUT/(spv.name+'.val.log')).write_text(val.stdout+'\n'+val.stderr)
            files.append({'path':str(spv),'sha256':sha(spv),'val_exit':val.returncode})
        r['spirv']=files;(OUT/'receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
    finally:os.close(fd)

if __name__=='__main__':main()
