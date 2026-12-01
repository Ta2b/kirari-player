#!/usr/bin/env python3
"""Recompile/relink selected CPU prepare units using frozen RC11 Release objects."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130'
BASE=UP/'rc115-stack-only-candidate'
OLD=UP/'src'
BUILD=UP/'build'
OVER=HERE/'overlay'
OUT=HERE/'out'


def run(args,log):
    with log.open('x') as f:
        print(shlex.join(map(str,args)),file=f,flush=True)
        p=subprocess.run(list(map(str,args)),cwd=BUILD,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode: raise RuntimeError(f'{p.returncode}: {log}')


def compile_one(rel,output,stage):
    src=OVER/rel
    if not src.exists():
        src=BASE/rel
        assert src.read_bytes()==(OLD/rel).read_bytes(),rel
    entries=json.loads((BUILD/'compile_commands.json').read_text())
    row=next(r for r in entries if Path(r['file'])==OLD/rel)
    args=shlex.split(row['command'])
    args[1:1]=['-Werror','-I'+str(OVER/'src'),'-I'+str(BASE/'tests/unit/prepare')]
    args[args.index('-o')+1]=str(output)
    args[args.index('-c')+1]=str(src)
    for i,arg in enumerate(args):
        if arg.startswith('-DKIRARI_PREPARE_HELPER='):
            args[i]='-DKIRARI_PREPARE_HELPER="'+str(stage/'kirari_prepare_helper')+'"'
    run(args,output.with_suffix('.compile.log'))
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['red','green']);p.add_argument('--label');a=p.parse_args()
    label=a.label or a.mode
    if Path(label).name!=label or label in ('.','..'): raise ValueError('invalid label')
    stage=OUT/label;stage.mkdir()
    helper='tests/unit/prepare/helper.cpp';vendor='tests/unit/prepare/builder_vendor_test.cpp'
    files=[helper,vendor]
    # Changed CacheEntry lives only inside private prepare TUs/tests. Recompile its consumers.
    if a.mode=='green':
        files += ['src/prepare/cache.cpp','src/prepare/builder.cpp','src/prepare/cache_purge.cpp']
        files += ['tests/unit/prepare/'+x+'.cpp' for x in ('builder_certified_test','drba4k_prewarm_test','engine_cache_test','cache_test','cache_purge_test')]
    mapping={r:stage/(Path(r).stem+'.o') for r in files}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(compile_one,r,o,stage) for r,o in mapping.items()]
        for f in futures:f.result()
    libs=['src/prepare/libkirari_prepare.a','src/core/libkirari_core.a','/usr/lib/libz.so',
          'src/gpu/ir/libkirari_gpu_ir.a','src/kernels/libkirari_kernels.a','src/core/libkirari_core_log.a',
          '/home/ta2b/ajp-deps-main/lib/libspdlog.a']
    objs=[o for r,o in mapping.items() if r.startswith('src/')]
    run(['/usr/bin/c++','-O3','-DNDEBUG',mapping[helper],*objs,'-o',stage/'kirari_prepare_helper',*libs],stage/'helper.link.log')
    catchmain='/home/ta2b/ajp-deps-main/lib/libCatch2Main.a';catch='/home/ta2b/ajp-deps-main/lib/libCatch2.a'
    # Red is focused; green links all stock suite objects, replacing the affected files.
    tests=[mapping[vendor]]
    if a.mode=='green':
        test_dir=BUILD/'tests/unit/prepare/CMakeFiles/kirari_prepare_tests.dir'
        tests=[mapping.get('tests/unit/prepare/'+f.name.removesuffix('.o'),f) for f in sorted(test_dir.glob('*.cpp.o'))]
        assert mapping[vendor] in tests
    run(['/usr/bin/c++','-O3','-DNDEBUG',*tests,*objs,'-o',stage/'kirari_prepare_tests',catchmain,*libs,catch],stage/'tests.link.log')
    # Existing object files have original helper path; helper semantics unchanged outside new test modes.
    argv=[str(stage/'kirari_prepare_tests')]
    if a.mode=='red':argv+=['[receipts]']
    elif a.mode=='green':argv+=['[prepare]']
    # /tmp sandbox is a 280MiB volume and would mask BuilderFailed/retry as InsufficientSpace.
    temp=stage/'tmp';temp.mkdir()
    with (stage/'tests.log').open('x') as f:
        result=subprocess.run(argv,cwd=BUILD,env={**os.environ,'TMPDIR':str(temp)},stdout=f,stderr=subprocess.STDOUT)
    print(f'{a.mode}: test exit {result.returncode} — {stage}/tests.log',flush=True)
    raise SystemExit(result.returncode)


if __name__=='__main__':main()
