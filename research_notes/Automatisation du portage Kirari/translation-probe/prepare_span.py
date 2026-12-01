#!/usr/bin/env python3
"""Authenticate historical package and compile private quality-only RC11/Slang helpers. No GPU."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
FULL=ROOT/'reports/portabilite-kirari-20261130/span-full-vulkan'
sys.path.insert(0,str(FULL))
from prepare import CANDIDATE, ORIGINAL, compile_link, derive, need, sha

OUT=HERE/'span-preflight'
PACKAGE=ROOT/'build/lecteur-zml/slang-winograd-portes/paquet-sans-res'

def main():
    reuse=sys.argv[1:]==['--reuse-built']
    need((reuse and OUT.is_dir() and not (OUT/'receipt.json').exists()) or (not reuse and not OUT.exists()),'new preflight directory or explicit completed compile reuse')
    if not reuse: OUT.mkdir()
    need(sha(PACKAGE/'SHA256SUMS')=='bdb50f8a525f65107686c6db3075714a5f8b0f8b93d67faf4b68c82bdd3d25cf','historical exact package')
    subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=PACKAGE,check=True,timeout=20)
    shaders=sorted(PACKAGE.glob('*.spv'))
    need(len(shaders)==6,'six historical shaders')
    for shader in shaders:
        subprocess.run(['spirv-val','--target-env','vulkan1.2',shader],check=True,timeout=10)
    gate=CANDIDATE/'gpu/vulkan/backend/net_gate.cpp'
    need(sha(gate)==sha(ORIGINAL/'gpu/vulkan/backend/net_gate.cpp'),'base RC11 TU not identical')
    base=OUT/'base.cpp'
    wrapper=OUT/'gate.cpp'
    source='#define main original_vkgraph_main\n#include "base.cpp"\n#undef main\n' +f'#include "{gate}"\n#include "{HERE / "span_gate_export.inc"}"\n'
    if not reuse:
        base.write_text(derive());wrapper.write_text(source)
        compile_link(wrapper,OUT/'gate.o',OUT/'gate-export',OUT)
    else:
        need(base.read_text()==derive() and wrapper.read_text()==source,'reuse exact source')
    binary=OUT/'slang-quality'
    cmd=['c++','-std=c++23','-O2','-Wall','-Wextra','-Werror','-Wno-missing-field-initializers',
         '-I'+str(ROOT/'src'),'-I/home/ta2b/ajp-deps-main/include',str(HERE/'span_slang_quality.cpp'),'-lvulkan','-o',str(binary)]
    if not reuse:
        with (OUT/'slang-compile.log').open('x') as log:
            log.write(repr(cmd)+'\n');log.flush()
            subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=90)
    else:
        need((OUT/'slang-compile.log').read_text()==repr(cmd)+'\n' and binary.is_file() and (OUT/'gate-export').is_file(),'completed compile/link receipts')
    plan=json.loads((FULL/'choice-plan-v2.json').read_text())
    artifact=Path(plan['artifact'])
    if not artifact.is_file():
        artifact=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130/kirari-tfix-publiclibs.18g77nc7/profil/.cache/kirari/engines/vulkan'/artifact.name
    need(sha(artifact)==plan['artifact_sha256'],'real RC11 Vulkan artifact')
    result={'scope':'CPU compile only (no Vulkan API or GPU run)',
            'artifact':str(artifact),'artifact_sha256':sha(artifact),'gate_source_sha256':sha(gate),
            'gate_binary_sha256':sha(OUT/'gate-export'),'slang_binary_sha256':sha(binary),
            'package_sha256':sha(PACKAGE/'SHA256SUMS'),'shader_sha256':{p.name:sha(p) for p in shaders},
            'slang_command':cmd,'owner_gpu_authorization_required':True}
    (OUT/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
