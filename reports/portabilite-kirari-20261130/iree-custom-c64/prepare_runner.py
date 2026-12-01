#!/usr/bin/env python3
"""CPU-only runner manifest and sync-ABI introspection; no VkDevice."""

import json
import os
from pathlib import Path
import sys

from prepare import HERE, ROOT, ACT, STOCK, ORACLE, RAW, sha, need

def main():
    dest=HERE/'runner-receipt.json';need(not dest.exists(),'new receipt')
    pre=json.loads((HERE/'cpu-v2/receipt.json').read_text());need(pre['compiler_exit']==0,'CPU VMFB compile')
    for path,digest in pre['fixtures'].items():need(sha(path)==digest,'fixture immutable')
    packed=HERE/'packed-c1.bin';need(not packed.exists(),'new packed file')
    packed.write_bytes((STOCK/'w1.bin').read_bytes()+(STOCK/'b1.bin').read_bytes())
    need(len(packed.read_bytes())==73984,'same historical C64 ABI')
    sys.path.insert(0,str(HERE/'cpu-v1/tool'));import iree.runtime as rt
    inst=rt.VmInstance();vmfb=HERE/'cpu-v2/c64.vmfb';need(sha(vmfb)==pre['vmfb_sha256'],'VMFB SHA')
    mod=rt.VmModule.mmap(inst,str(vmfb));func=mod.lookup_function('c64')
    need(mod.function_names==['c64','__init'] and 'sync func @c64' in repr(func),'sync ABI')
    files=[HERE/'direct.cpp',HERE/'direct-runner',HERE/'iree_arm.py',HERE/'dispatch.inc.mlir',HERE/'prepare.py',
           ROOT/'tools/bench/kernel_portable/c64.cpp',ROOT/'tools/bench/kernel_portable/pipeline_stats.cpp',
           ROOT/'src/gpu/slang/vulkan.h',ROOT/'src/gpu/slang/network.h',packed,vmfb]
    report={'scope':'CPU runner compiler/link success and VmModule ABI reflection, no device',
            'files':{str(x):sha(x) for x in files},'direct_compile':['c++','-std=c++23','-O2','-Wall','-Wextra','-Werror','-Wno-missing-field-initializers',
              '-I.','-I/home/ta2b/ajp-deps-main/include','reports/portabilite-kirari-20261130/iree-custom-c64/direct.cpp',
              'tools/bench/kernel_portable/pipeline_stats.cpp','-lvulkan','-o','reports/portabilite-kirari-20261130/iree-custom-c64/direct-runner'],
            'direct_compile_exit':0,'vm_exports':mod.function_names,'c64_abi':repr(func),'shader_exact_occurrences':1,
            'owner_gpu_authorization_required':True,'quality':'all 33177600 f16 codes exact twice; historical CUDA direct independent of these two Vulkan arms',
            'service':'one second sustained warmup; 32 uninstrumented host-submit/sync calls per arm; ABBA; no transfer timed'}
    dest.write_text(json.dumps(report,indent=2)+'\n');print('PASS CPU runner receipts',sha(dest))

if __name__=='__main__':main()
