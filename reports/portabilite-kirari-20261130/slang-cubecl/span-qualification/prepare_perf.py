#!/usr/bin/env python3
"""Dérive mécaniquement les probes qualité vertes, ajoute uniquement la mesure résidente."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
FP16=HERE.parent/'fp16'
OUT=HERE/'perf-cpu'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def replace(s,old,new):
    if s.count(old)!=1:raise RuntimeError('ancre source différente '+old)
    return s.replace(old,new)


def derive(name):
    orig=FP16/name/'probe.cpp';s=orig.read_text()
    s=replace(s,'#include "../../../../../src/gpu/slang/network.h"','#include "gpu/slang/network.h"')
    s=replace(s,'require(argc==8,"arguments");','require(argc==10,"arguments: ... KIND WHOLE|STAGES REPS");')
    # Seul chemin mesure : les plans, shaders, formes, vues et gardes device ne changent pas.
    args='const std::string_view mode=argv[8];require(mode=="whole"||mode=="stages","mode");const U reps=dimension(argv[9],32);'
    if name=='vertical-wino':
        s=replace(s,'Network net(gpu,p,1,false,{w,h});net.initialize(Endpoints::Host,folder/"x.f16");Bytes actual(size);net.execute_host(x,actual);\n  std::ofstream f(out,std::ios::binary);f.write(reinterpret_cast<const char*>(actual.data()),static_cast<std::streamsize>(actual.size()));f.close();require(f.good(),"sortie incomplète");\n  verify(actual,ref,kind=="dyadic");return 0;',
                  args+'Network net(gpu,p,reps,mode=="stages",{w,h});net.execute(folder/"x.f16",out);\n  verify(read(out),ref,kind=="dyadic");return 0;')
    else:
        s=replace(s,'require(arm=="split-gate"||arm=="split-cat"||arm=="gate-stock"||arm=="gate-native-like"||arm=="gate-cat-stock","arm");',
                  'require(arm=="split-gate"||arm=="gate-stock","seuls bras gate stock qualifiés");')
        s=replace(s,'Network net(gpu,p,1,false,{w,h});net.initialize(Endpoints::Host,folder/"x.f16");Bytes out(n);net.execute_host(x,out);\n std::ofstream f(output,std::ios::binary);f.write(reinterpret_cast<const char*>(out.data()),static_cast<std::streamsize>(out.size()));f.close();require(f.good(),"sortie incomplète");verify(out,ref,kind=="control");return 0;',
                  args+'Network net(gpu,p,reps,mode=="stages",{w,h});net.execute(folder/"x.f16",output);\n verify(read(output),ref,kind=="control");return 0;')
    return orig,s


def main():
    OUT.mkdir();receipts=[]
    for name in ('vertical-wino','gate-cat'):
        orig,s=derive(name);src=OUT/(name+'.cpp');src.write_text(s);binary=OUT/name
        cmd=['g++','-std=c++23','-O2','-Wall','-Wextra','-Werror','-Wno-missing-field-initializers',
             '-I'+str(ROOT/'src'),'-I/home/ta2b/Documents/AnimeJaNai-AutoHDR/vulkan-headers/include',str(src),'-l:libvulkan.so.1','-o',str(binary)]
        with (OUT/(name+'.compile.log')).open('x') as f:
            print(shlex.join(cmd),file=f,flush=True);subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
        subprocess.run([binary,'--help'],check=True)
        receipts.append({'family':name,'quality_source_sha256':sha(orig),'quality_binary_sha256':sha(FP16/name/'probe'),
                         'source_sha256':sha(src),'binary_sha256':sha(binary),'binary':str(binary), 'compile':cmd})
    paths=[ROOT/'src/gpu/slang'/x for x in ('network.h','plan.h','vulkan.h')]
    (OUT/'plan.json').write_text(json.dumps({'gpu':False,'arms':receipts,'headers':{str(p):sha(p) for p in paths}},indent=2)+'\n')


if __name__=='__main__':main()
