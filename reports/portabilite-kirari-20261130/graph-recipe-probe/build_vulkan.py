#!/usr/bin/env python3
"""Build one private Vulkan test using the exact existing Release test flags/objects."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

from recipe import render_dispatches

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130'
SRC=UP/'src'
RC=UP/'rc115-stack-only-candidate'
BUILD=UP/'build'
OUT=ROOT/'build/chantier-nvidia/graph-recipe-probe'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--perf',action='store_true');args=parser.parse_args()
    suffix='_perf' if args.perf else ''
    paths=('src/kernels/glsl/warp_blend.comp','src/kernels/glsl/warp_blend.glsl',
           'src/gpu/vulkan/compute/kernel_runner.cpp','src/gpu/vulkan/compute/recording.cpp',
           'tests/unit/vk_compute/rig.cpp','tests/unit/vk_compute/rig.h')
    provenance={p:sha(SRC/p) for p in paths}
    if any(provenance[p]!=sha(RC/p) for p in paths):raise RuntimeError('source Vulkan RC11 différente')
    recipe=json.loads((HERE/'warp-recipe.json').read_text())
    if args.perf:
        for resource in recipe['resources'].values():resource['shape'][-2:]=[1080,1920]
        for op in recipe['operations']:op['launch']['grid']=[120,68,1]
        (OUT/'warp-recipe-1080.json').write_text(json.dumps(recipe,indent=2)+'\n')
    generated=OUT/f'recipe_generated{suffix}.inc';generated.write_text(render_dispatches(recipe))
    entries=json.loads((BUILD/'compile_commands.json').read_text())
    row=next(r for r in entries if r['file'].endswith('/tests/unit/vk_compute/warp_test.cpp'))
    cmd=shlex.split(row['command']);pos=cmd.index('-o')
    obj=OUT/f'vulkan_recipe_test{suffix}.o';cmd[pos+1]=str(obj);cmd[cmd.index(row['file'])]=str(HERE/'vulkan_recipe_test.cpp')
    cmd += ['-I'+str(SRC/'tests/unit/vk_compute'),'-I'+str(OUT),'-Werror']
    if args.perf:cmd.append('-DKIRARI_GRAPH_PERF')
    env=dict(os.environ,TMPDIR=str(OUT/'tmp'))
    with (OUT/f'vulkan-compile{suffix}.log').open('wb') as log:
        subprocess.run(cmd,cwd=row['directory'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    linkline=subprocess.check_output(['ninja','-C',str(BUILD),'-t','commands','kirari_vk_compute_tests'],text=True).splitlines()[-1]
    link=shlex.split(linkline)
    if link[:2]!=[':','&&'] or link[-2:]!=['&&',':']:raise RuntimeError('commande link inattendue')
    link=[s for s in link[2:-2] if not s.startswith('-Wl,--dependency-file=')]
    binary=OUT/f'vulkan_recipe_test{suffix}';pos=link.index('-o');link[pos+1]=str(binary);link.insert(pos,str(obj))
    with (OUT/f'vulkan-link{suffix}.log').open('wb') as log:
        subprocess.run(link,cwd=BUILD,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    report={'scope':'CPU Release private relink; no Vulkan execution','source_sha256':provenance,'compile':cmd,
            'link':link,'object_sha256':sha(obj),'binary_sha256':sha(binary),
            'generated_sha256':sha(generated)}
    (OUT/f'vulkan-build{suffix}.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
