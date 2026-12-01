#!/usr/bin/env python3
"""One fixed real-shape MLIR specialization, same operations as the tiny manual dialect."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

from probe import HERE, ROOT, sha

OUT=HERE/'large-cpu-v1'

def main():
    assert not OUT.exists();OUT.mkdir();dumps=OUT/'binaries';dumps.mkdir()
    base=HERE/'pool_gpu_dialect.mlir';source=base.read_text()
    # Constants and shapes only: 17x31 -> 540x960, no arithmetic/source changes.
    source=source.replace('H17 W31','H540 W960').replace('H34 W62','H1080 W1920')
    for old,new in ((17,540),(31,960),(62,1920),(527,518400),(2108,2073600)):
        source=re.sub(r'\b'+str(old)+r'\b',str(new),source)
        source=re.sub(r'%c'+str(old)+r'\b','%c'+str(new),source)
    source=source.replace('6324xf16','6220800xf16').replace('1581xf16','1555200xf16')
    mlir=OUT/'pool_gpu.mlir';mlir.write_text(source)
    sys.path.insert(0,str(ROOT/'reports/portabilite-kirari-20261130/iree-burn'))
    from run_iree import NATIVE,unpack
    prefix=ROOT/'reports/portabilite-kirari-20261130/iree-custom-c64/cpu-v1/tool';fd=unpack('compiler',prefix)
    try:
        opt=prefix/NATIVE/'iree-opt';cc=prefix/NATIVE/'iree-compile'; dialect=OUT/'pool.spirv.mlir'
        low=[str(opt),str(mlir),'--convert-gpu-to-spirv','--spirv-lower-abi-attrs','-o',str(dialect)]
        p=subprocess.run(low,capture_output=True,text=True,timeout=45);(OUT/'lower.log').write_text(p.stdout+'\n'+p.stderr);assert p.returncode==0
        text=dialect.read_text();start=text.index('  spirv.module');end=text.index('  gpu.module',start)
        spirv=text[start:end].strip().replace('Logical GLSL450 {','Logical GLSL450 requires #spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]> {',1)
        # Reuse exact already-serialized HAL wrapper; change only generated module and launch dimensions.
        old_wrapper=(HERE/'serialize-cpu-v1/pool_hal_target.mlir').read_text()
        start=old_wrapper.index('spirv.module @');end=old_wrapper.rindex('\n      }\n    }\n  }\n}')
        body=old_wrapper[:start]+spirv+old_wrapper[end:]
        body=body.replace('%x = arith.constant 2 : index','%x = arith.constant 60 : index').replace('%y = arith.constant 2 : index','%y = arith.constant 34 : index')
        wrapper=OUT/'pool_hal_target.mlir';wrapper.write_text(body)
        cmd=[str(cc),str(wrapper),'--compile-from=executable-targets','--compile-to=hal', '--iree-hal-target-device=vulkan',
             '--iree-vulkan-target=ada','--iree-vulkan-dispatch-abi=descriptors','--iree-hal-link-executables=false',
             '--iree-hal-dump-executable-binaries-to='+str(dumps),'-o',str(OUT/'pool_hal.mlir')]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=45);(OUT/'serialize.log').write_text(p.stdout+'\n'+p.stderr);assert p.returncode==0
        spv,=dumps.glob('*.spv');p=subprocess.run(['spirv-val','--target-env','vulkan1.2',spv],capture_output=True,text=True,timeout=10)
        (OUT/'spirv-val.log').write_text(p.stdout+'\n'+p.stderr);assert p.returncode==0
        dis=subprocess.check_output(['spirv-dis',spv],text=True,timeout=10);(OUT/'pool.spvasm').write_text(dis)
        assert 'OpExecutionMode %pool LocalSize 16 16 1' in dis and 'Binding 0' in dis and 'Binding 1' in dis
        report={'scope':'manual MLIR source constants/shapes specialized for real H540 W960; CPU only',
                'source_base_sha256':sha(base),'source_mlir_sha256':sha(mlir),'spirv_sha256':sha(spv),'shader':str(spv),
                'lower_exit':0,'serialize_exit':0,'spirv_val_exit':0,'grid':[60,34,1],'shape':[540,960],
                'lower_command':low,'serialization_command':cmd}
        (OUT/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    finally:os.close(fd)

if __name__=='__main__':main()
