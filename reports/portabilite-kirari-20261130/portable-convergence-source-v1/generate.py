#!/usr/bin/env python3
"""Generate and verify sparse RC11 patches from the actually qualified private overlays.

No production checkout changes, no GPU, no opaque embedded stock shader extraction.
"""
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130';BASE=UP/'rc115-stack-only-candidate';BUILD=UP/'build';REPORT=HERE.parent
TF=REPORT/'slang-cubecl/tfix-glue';COR=TF/'backend-private-corrected-v1';LEVELS=TF/'backend-private-levels-v1';PUBLIC=TF/'backend-public-catalog-v1';CONF=REPORT/'tfix-conf-pack-reuse-v1';DUAL=REPORT/'rife-fused-diagnostic/wide-private/dual-engine-private';MOTION=DUAL.parent/'motion-b2-private/reader-private'
SH=UP/'rife-dual-engine-private-v1/compile';B2=UP/'rife-motion-b2-engine-private-v1/compile';SCRATCH=UP/'portable-convergence-source-v1';CAP=100*1024**2
BACK=Path('src/gpu/vulkan/backend');GL=Path('src/kernels/glsl/rife_mixed_private');SHADERS=('cast','entry','early','late','finish','late_b2')


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def h(b):return hashlib.sha256(b).hexdigest()


def replace(b,old,new):
    assert b.count(old)==1,old
    return b.replace(old,new)


def diff(old,new,path):
    a=[] if old is None else old.decode('utf-8').splitlines(keepends=True);b=new.decode('utf-8').splitlines(keepends=True)
    assert all(x.endswith('\n') for x in a+b),path
    return ''.join(difflib.unified_diff(a,b,fromfile='/dev/null' if old is None else 'a/'+str(path),tofile='b/'+str(path)))


def run(argv,cwd,timeout=60):return subprocess.check_output(list(map(str,argv)),cwd=cwd,stderr=subprocess.STDOUT,text=True,timeout=timeout)


def main():
    global HERE,SCRATCH
    v2='--v2' in sys.argv[1:];assert sys.argv[1:] in ([],['--v2'])
    if v2:
        HERE=REPORT/'portable-convergence-source-v2';SCRATCH=UP/'portable-convergence-source-v2';HERE.mkdir()
    assert BASE.is_dir() and not SCRATCH.exists() and not (HERE/'receipt.json').exists() and shutil.disk_usage(UP).free>CAP+128*1024**2
    # Exact winning parent chain; the dual stock vulkan_backend.cpp must NOT overwrite corrected TFix.
    spec=json.loads((CONF/'combined-dual/build.json').read_text());dual=json.loads((DUAL/'build-v1.json').read_text());assert sha(UP/'portable-combined-dual-conf-v1/stage/kirari_backend_vulkan.so')==spec['module_sha256']
    desired={};provenance={};shadowed=[]
    def add(dst,src,tag,b=None):
        if dst in desired:shadowed.append({'path':str(dst),'old':provenance[dst]['tag'],'new':tag})
        desired[dst]=src.read_bytes() if b is None else b;provenance[dst]={'tag':tag,'source':str(src),'source_sha256':sha(src),'transformed':b is not None}
    for folder,label in ((COR,'TFix corrected'),(LEVELS,'TFix light/strong/full private levels'),(PUBLIC,'TFix private4 public namespace'),(CONF,'TFix conf two-phase')):
        overlay=folder/'overlay'
        for src in sorted(overlay.rglob('*')):
            if src.is_file():add(src.relative_to(overlay),src,label)
    if v2:
        diag=TF/'backend-private-reviewed/diagnostic-src/player_engines.cpp';proof=json.loads((COR/'relink-receipt.json').read_text())
        assert sha(diag)=='51539aeceb233818d67d1603eafbfd7ce42e5e12dda91a8827d7a0e9b41ea7b0' and sha(diag) in json.dumps(proof)
        add(Path('src/app/play/player_engines.cpp'),diag,'TFix diagnostic app opt-in exact, no injected-failure hook')
    for name in ('rife_fused_engine.h','rife_fused_engine.cpp','vulkan_rife_fused.cpp','entry.cpp'):
        src=DUAL/'overlay'/BACK/name;assert sha(src)==dual['sources'][name]['overlay_sha256'];add(BACK/name,src,'RIFE dual exact')
    assert desired[BACK/'vulkan_backend.cpp']==(COR/'overlay'/BACK/'vulkan_backend.cpp').read_bytes()
    assert desired[BACK/'tfix_fused_engine.cpp']==(CONF/'overlay'/BACK/'tfix_fused_engine.cpp').read_bytes()
    for name in ('cast','entry','early','late'):
        add(GL/(name+'.comp'),SH/'glsl'/(name+'.comp'),'RIFE dual GLSL exact')
    add(GL/'rife_fused.glsl',SH/'glsl/rife_fused.glsl','RIFE normalized grid common exact')
    add(GL/'late_b2.comp',B2/'glsl/late.comp','RIFE motion B2 GLSL exact')
    add(GL/'finish/finish.comp',SH/'glsl/finish-inc/finish.comp','RIFE finish GLSL exact')
    add(GL/'finish/rife_fused.glsl',SH/'glsl/finish-inc/rife_fused.glsl','RIFE finish half grid exact')
    # Source-level build glue: use normal project glslc/spirv-val/dependency and endian embed.
    cmake=Path('cmake/KirariSpirv.cmake');old=(BASE/cmake).read_bytes();new=replace(old,b'-I "${KIRARI_KERNELS_GLSL_DIR}" -I "${source_dir}" ${define_flags}',b'-I "${KIRARI_KERNELS_GLSL_DIR}" -I "${source_dir}" ${ARGN} ${define_flags}');add(cmake,BASE/cmake,'CMake include extension for private GLSL subfolder',new)
    cm=BACK/'CMakeLists.txt';original=desired[cm];snippet=b'''# Colle RIFE mixte : les six variantes distinctes propres au prototype.
# Les .inc sont des sorties du compilateur, jamais un catalogue binaire versionne.
set(rife_private_glsl "${PROJECT_SOURCE_DIR}/src/kernels/glsl/rife_mixed_private")
set(rife_private_inc "${CMAKE_CURRENT_BINARY_DIR}/rife_private_spirv")
file(MAKE_DIRECTORY "${rife_private_inc}")
set(rife_private_outputs "")
foreach(name IN ITEMS cast entry early late finish late_b2)
  set(src "${rife_private_glsl}/${name}.comp")
  set(defines KIRARI_TENSOR_F16)
  if(name STREQUAL early)
    list(APPEND defines MIXED_EARLY)
  elseif(name STREQUAL finish)
    set(src "${rife_private_glsl}/finish/finish.comp")
  endif()
  _kirari_spirv_command("${src}" "rife_private_${name}" "${defines}" "${rife_private_inc}" inc
    -I "${PROJECT_SOURCE_DIR}/src/kernels/glsl")
  list(APPEND rife_private_outputs "${inc}")
endforeach()
target_sources(kirari_vk_backend PRIVATE ${rife_private_outputs})
target_include_directories(kirari_vk_backend PRIVATE "${rife_private_inc}")

'''
    marker="# La bibliothèque chargée à l'exécution lie ces bibliothèques statiques : code indépendant de\n".encode();new=replace(original,marker,snippet+marker)
    add(cm,COR/'overlay'/cm,'CMake TFix corrected plus RIFE private shader generation',new)
    header=('#pragma once\n#include <cstdint>\n\n// Colle privée, générée par glslc + spirv-val au build.\nnamespace mixed_spirv {\n'+''.join(f'inline constexpr std::uint32_t {n}[] = {{\n#include "rife_private_{n}.spv.inc"\n}};\n' for n in SHADERS)+'}  // namespace mixed_spirv\n').encode();add(BACK/'mixed_spirv.h',SH/'mixed_spirv.h','CMake generated-array wrapper (same six arrays)',header)
    changes={k:v for k,v in desired.items() if not (BASE/k).is_file() or (BASE/k).read_bytes()!=v};base_sha={str(k):sha(BASE/k) if (BASE/k).is_file() else None for k in changes}
    patch=HERE/'0001-tfix-private4-conf-rife-dual.patch';patch.write_text(''.join(diff((BASE/k).read_bytes() if (BASE/k).is_file() else None,v,k) for k,v in sorted(changes.items())))
    # Optional app motion consumer: actual separately GPU-qualified local B2 source, ONLY opt-in renamed.
    # Never claim the combined public motion graph or this optional app has been executed.
    apprel=Path('src/app/play/chain_rife.cpp');appsrc=MOTION/'chain_rife.cpp';m=json.loads((MOTION/'prepare-v2.json').read_text());assert sha(appsrc)==m['private_tu_sha256'] and sha(BASE/apprel)==m['original_tu_sha256']
    appnew=replace(appsrc.read_bytes(),b'KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE',b'KIRARI_AB_RIFE_VK_GRID_DUAL_MOTION_PRIVATE');app=HERE/'0002-OPTIONAL-rife-dual-motion-reader.patch';app.write_text(diff((BASE/apprel).read_bytes(),appnew,apprel))
    # Sparse proof: source copies ONLY affected paths plus shader dependencies. No worktree or Git changes.
    SCRATCH.mkdir();srcroot=SCRATCH/'src-tree';srcroot.mkdir()
    for k in [*changes,apprel]:
        if (BASE/k).is_file():dst=srcroot/k;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(BASE/k,dst)
    for f in (patch,app):run(['patch','--batch','--fuzz=0','--dry-run','-p1','-i',f],srcroot);run(['patch','--batch','--fuzz=0','-p1','-i',f],srcroot)
    assert all((srcroot/k).read_bytes()==v for k,v in changes.items()) and (srcroot/apprel).read_bytes()==appnew
    # Real CMake mini-target, same helper + exact snippet; no application compile or GPU.
    for k in (Path('src/gpu/vulkan/compute/vulkan.h'),Path('src/kernels/glsl/tensor.glsl')):
        dst=srcroot/k;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(BASE/k,dst)
    generated=SCRATCH/'generated';generated.mkdir();shutil.copy2(BUILD/'src/kernels/glsl/kirari_kernels_spec.glsl',generated/'kirari_kernels_spec.glsl')
    top=srcroot/'CMakeLists.txt';top.write_text('cmake_minimum_required(VERSION 3.25)\nproject(PortableRifeProof LANGUAGES CXX)\nset(KIRARI_GLSLC /usr/bin/glslc)\nset(KIRARI_KERNELS_GLSL_DIR "'+str(generated)+'")\nadd_custom_target(kirari_kernels_glsl_header)\ninclude("${PROJECT_SOURCE_DIR}/cmake/KirariSpirv.cmake")\nadd_library(kirari_vk_backend STATIC proof.cpp)\n'+snippet.decode()+'target_include_directories(kirari_vk_backend PRIVATE "${PROJECT_SOURCE_DIR}/src/gpu/vulkan/backend")\n')
    (srcroot/'proof.cpp').write_text('#include "mixed_spirv.h"\n#include <cstddef>\nstd::size_t sum_arrays() { return '+ '+'.join(f'sizeof(mixed_spirv::{n})' for n in SHADERS)+'; }\n');cmakebuild=SCRATCH/'mini-build';log=run(['cmake','-S',srcroot,'-B',cmakebuild,'-G','Ninja','-DKIRARI_REQUIRE_SPIRV_VAL=ON'],SCRATCH);(HERE/'cmake-configure.log').write_text(log)
    log=run(['cmake','--build',cmakebuild,'--target','kirari_vk_backend','--parallel','1'],SCRATCH,timeout=120);(HERE/'cmake-build.log').write_text(log)
    hashes={n:sha(cmakebuild/'rife_private_spirv'/('rife_private_'+n+'.spv')) for n in SHADERS};assert hashes==spec['six_rife_glue_sha256'],hashes
    conf_out=SCRATCH/'tfix_vk_conf.spv';conf_source=srcroot/'src/kernels/glsl/tfix_vk_conf.comp';cmd=['/usr/bin/glslc','--target-env=vulkan1.2','-Werror','-O','-I',str(generated),'-I',str(conf_source.parent),'-I',str(BASE/'src/kernels/glsl'),'-o',str(conf_out),str(conf_source)];run(cmd,SCRATCH);run(['spirv-val','--target-env','vulkan1.2',conf_out],SCRATCH);assert sha(conf_out)==spec['conf_shader_sha256']
    size=sum(x.stat().st_size for x in SCRATCH.rglob('*') if x.is_file());assert size<CAP
    rec={'scope':'source series against exact RC11 11.5 stack-only isolated source, no product checkout or GPU; stock catalogue recompiled via regular source build, not binary extraction','base':str(BASE),'base_file_sha256':base_sha,'changes':{str(k):provenance[k]|{'final_sha256':h(v)} for k,v in changes.items()},'overridden_layers':shadowed,'patch_sha256':{f.name:sha(f) for f in (patch,app)},'patch_apply':'patch --dry-run + sparse application, zero fuzz, all changed files exact target SHA','optional_app':{'path':str(apprel),'base_sha256':sha(BASE/apprel),'prior_tu_sha256':sha(appsrc),'final_sha256':h(appnew),'sole_delta':'private app opt-in renamed, separate from module flag, never implicitly activated'},'combined_module_receipt_sha256':sha(CONF/'combined-dual/build.json'),'six_spirv_sha256_exact':hashes,'conf_spirv_sha256_exact':sha(conf_out),'cmake_mini_source_build':'PASS (6 glslc/spirv-val/dependency/embed, C++ compile/link static)','scratch_bytes':size,'cap_bytes':CAP,'limitations':['not clean full application build; source-stock catalogue may differ from published RC11 blobs','optional motion app source not compiled or combined-public motion qualified','model FP32 preparation is external; no new model bytes or plans distributed','not promoted; full chain cadence remains red']};(HERE/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print('PASS source convergence',len(changes),'files + optional app',size)


if __name__=='__main__':main()
