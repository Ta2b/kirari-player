#!/usr/bin/env python3
"""CPU compile 0003-v2 tests/entry/routes and execute only pure Catch2 contracts, no Vulkan initialization."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130';BUILD=UP/'build';BASE=UP/'rc115-stack-only-candidate';DEST=UP/'portable-convergence-tests-v2';TREE=DEST/'src-tree';INC=UP/'portable-convergence-source-v2/mini-build/rife_private_spirv';OBJ=DEST/'objects';CAP=100*1024**2
BACK='src/gpu/vulkan/backend/';TEST='tests/unit/vk_backend/'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    global DEST,TREE,OBJ
    v3='--v3' in sys.argv[1:];assert sys.argv[1:] in ([],['--v3']);tag='v3' if v3 else 'v2'
    logdir=HERE/('tests-cpu-'+tag);logdir.mkdir();result=HERE/('tests-cpu-'+tag+'.json');receipt=HERE/('tests-patch-receipt-'+tag+'.json')
    if v3:DEST=UP/'portable-convergence-tests-v3';TREE=DEST/'src-tree';OBJ=DEST/'objects'
    assert not OBJ.exists() and not result.exists();OBJ.mkdir();proof=json.loads(receipt.read_text());db=json.loads((BUILD/'compile_commands.json').read_text());rec={}
    def compile(rel,template,mode,extra=()):
        overlay=TREE/rel;src=overlay if overlay.is_file() else BASE/rel
        if rel in proof['changes']:assert sha(src)==proof['changes'][rel]['after_sha256']
        row,=[r for r in db if r['file'].endswith('/'+template)];raw=shlex.split(row['command']);argv=[raw[0],'-I'+str(TREE/'src'),'-I'+str(INC)];i=1
        while i<len(raw):
            arg=raw[i];i+=1
            if arg=='-o':i+=1;continue
            if arg in ('-c',row['file']):continue
            argv.append(arg.replace(str(UP/'src'),str(BASE)))
        name=Path(rel).name+'-'+mode;log=logdir/(name+'.log');out=OBJ/(name+'.o');argv.extend(extra)
        argv+=['-Werror', '-fsyntax-only',str(src)] if mode.startswith('syntax') else ['-O2','-ffunction-sections','-fdata-sections','-Werror','-c',str(src),'-o',str(out)]
        with log.open('x') as stream:stream.write(shlex.join(argv)+'\n');stream.flush();subprocess.run(argv,cwd=row['directory'],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=120)
        rec[name]={'source_sha256':sha(src),'command':argv,'log_sha256':sha(log),'object_sha256':sha(out) if out.exists() else None};return out
    # Distinguish shipping no-legacy and tests-enabled routes at compile time. No whole backend link here.
    for mode,flags in (('syntax-release',()),('syntax-tests',('-DKIRARI_RIFE_LEGACY_TEST_ENGINE',))):compile(BACK+'vulkan_backend.cpp',BACK+'vulkan_backend.cpp',mode,flags)
    for stem,template in (('vulkan_rife_fused.cpp','vulkan_rife_fused.cpp'),('vulkan_rife_dual.cpp','vulkan_rife_fused.cpp'),('entry.cpp','entry.cpp')):compile(BACK+stem,BACK+template,'syntax')
    # Legacy test sources are not modified; ensure they still compile with the separated helpers and new internal options.
    for f in ('rife_fused_test.cpp','rife_fused_chain_test.cpp','backend_rig.cpp'):compile(TEST+f,TEST+f,'syntax')
    dual=compile(BACK+'rife_dual_engine.cpp',BACK+'rife_fused_engine.cpp','object')
    legacy=compile(BACK+'rife_fused_engine.cpp',BACK+'rife_fused_engine.cpp','object')
    test=compile(TEST+'rife_dual_test.cpp',TEST+'rife_fused_test.cpp','object')
    # Link only registered CPU contract tests + actual production key/whitelist/range functions;
    # unresolved GPU implementation sections are dead-stripped, no dummy GPU definitions or context.
    lib=Path('/home/ta2b/ajp-deps-main/lib');binary=OBJ/'rife-dual-cpu-contracts';argv=['/usr/bin/c++','-Wl,--gc-sections',str(test),str(dual),str(legacy),str(lib/'libCatch2Main.a'),str(lib/'libCatch2.a'),'-pthread','-o',str(binary)];log=logdir/'dual-cpu-link.log'
    with log.open('x') as stream:stream.write(shlex.join(argv)+'\n');stream.flush();subprocess.run(argv,cwd=BUILD,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=120)
    listing=subprocess.check_output([str(binary),'--list-tests'],text=True,timeout=10);assert 'RIFE dual : contrat FP32 préfixe et mode B2' in listing and 'RIFE dual : whitelist géométrie mode et warp' in listing and 'RIFE dual : namespace distinct et aucune activation implicite' in listing;(logdir/'dual-cpu-list.log').write_text(listing)
    run=subprocess.check_output([str(binary),'[rife_dual_cpu]'],text=True,timeout=10);assert 'All tests passed' in run;(logdir/'dual-cpu-tests.log').write_text(run)
    size=sum(x.stat().st_size for x in DEST.rglob('*') if x.is_file());assert size<CAP
    result.write_text(json.dumps({'scope':'three actual CPU Catch2 contracts, legacy/dual helpers/source compile; release and test-enabled routes syntax; no full clean module link, no GPU','gpu':False,'patch_receipt_sha256':sha(receipt),'compiles':rec,'link':argv,'binary_sha256':sha(binary),'run':run,'scratch_bytes':size},indent=2)+'\n');print(run.strip())


if __name__=='__main__':main()
