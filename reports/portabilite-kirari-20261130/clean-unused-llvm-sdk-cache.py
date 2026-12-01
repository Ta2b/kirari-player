#!/usr/bin/env python3
"""Remove only package-cache entries exclusive to the retired incompatible LLVM17/18 SDKs."""
import argparse
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[2]
SDK=ROOT/'build/chantier-nvidia/portable-toolchains-v1'
CACHE=SDK/'mamba-root/pkgs/https/conda.anaconda.org/conda-forge/linux-64'


def packages(name):
    data=json.loads((SDK/(name+'-plan.json')).read_text())
    return {x['fn'].removesuffix('.conda').removesuffix('.tar.bz2') for x in data['actions']['LINK']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--apply',action='store_true');args=p.parse_args()
    retired=packages('llvm17')|packages('llvm18');active=packages('llvm23')|packages('dpcpp')|packages('lld20')
    for stem in ('llvm17','llvm18'):
        if any((SDK/stem/'conda-meta').glob('*.json')):raise RuntimeError('retired env still contains packages')
    targets=[]
    for name in sorted(retired-active):
        if '/' in name or name in ('','.','..'):raise RuntimeError('invalid package name')
        x=CACHE/name
        if not x.exists():continue
        if x.is_symlink() or not x.is_dir() or x.resolve().parent!=CACHE.resolve() or not (x/'info/index.json').is_file():raise RuntimeError('not an extracted package: '+str(x))
        targets.append(x)
    info={'scope':'only retired SDK17/18 extracted packages exclusive to those envs; reproducible with saved explicit plans','count':len(targets),'targets':[str(x) for x in targets],'applied':args.apply}
    if args.apply:
        for x in targets:shutil.rmtree(x)
        (SDK/'clean-llvm-retired-exclusive.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({k:v for k,v in info.items() if k!='targets'}))


if __name__=='__main__':main()
