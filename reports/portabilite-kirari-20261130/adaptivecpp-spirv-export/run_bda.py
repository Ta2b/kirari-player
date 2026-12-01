#!/usr/bin/env python3
"""Exact AdaptiveCpp JIT BDA standalone proof; CPU preparation, GPU only reservation."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

HERE=Path(__file__).resolve().parent;REPORT=HERE.parent;ROOT=HERE.parents[2]
WORK=ROOT/'build/chantier-nvidia/portable-syclomatic-pool-20261130/adaptive-vulkan-ce-v1'
FIX=ROOT/'build/chantier-nvidia/portable-slang-rhi-20261130/pool-fixtures-v1'
PRE=HERE/'bda-preflight-v1.json';BIN=HERE/'pool-bda-vk';CASES=('16x16-half','22x18-half','960x540-half')
VAR={
    'emulated':('appdb-v3/apps/pool-acpp-vulkan-v3-16571603446737300289/jit-cache/753621575735328668.3723972687054274165.jit','0272ba3eb322463429bcd1aa05121af980be9eb8c9b2b87e0590846e6b3df3df','actual-pool-v3.reflection.json','v3'),
    'native':('appdb-native-half/apps/pool-acpp-vulkan-native-half-15508051318633732171/jit-cache/13268434304942083444.17325223163929397244.jit','b849afa9fbb0ae29dfa000dd47cec2b7bc444b5cb9c8873dc4f8c028e9516fdd','actual-native-half.reflection.json','native-half'),
}


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def need(condition,reason):
    if not condition:raise RuntimeError(reason)
def rec(path,digest=None):
    p=Path(path);s=sha(p);need(digest is None or s==digest,'SHA '+str(p));return {'path':str(p),'sha256':s,'bytes':p.stat().st_size}
def dump(path,value):
    with Path(path).open('x') as out:json.dump(value,out,indent=2,allow_nan=False);out.write('\n')


def source_contract():
    shader={};fixtures={}
    for mode,(path,digest,reflection,suffix) in VAR.items():
        jit=WORK/path;q=read(HERE/reflection);need(q['sha256']==digest and q['spirv_val_vulkan12'] and q['memory_model']==['PhysicalStorageBuffer64','GLSL450'],'SPIR-V validation/reflection')
        k,=q['kernels'];need(k['required_local_size']==[16,16,1] and q['workgroup_spec_ids'] is None and not q['all_spec_ids'] and k['push_bytes']==24 and not k['ubos'],'fixed pipeline contract')
        need([(a['ordinal'],a['offset'],a['size'],a['pointer'],a['storage']) for a in k['args']]==[(0,0,8,True,'push'),(1,8,8,True,'push'),(2,16,4,False,'push'),(3,20,4,False,'push')],'ABI tuple')
        caps={'Shader','Int64','Int16','PhysicalStorageBufferAddresses'}|({'Float16'} if mode=='native' else set());need(set(q['capabilities'])==caps,'capability exact')
        subprocess.run(['spirv-val','--target-env','vulkan1.2',str(jit)],check=True,timeout=10)
        shader[mode]={'jit':rec(jit,digest),'reflection':rec(HERE/reflection),'entry':k['entry'],'local':[16,16,1],'float16':mode=='native'}
    need(shader['native']['entry']==shader['emulated']['entry'],'mangled entry differs')
    # Reflected ordinals have blank ArgumentInfo names. Mapping is independently
    # verified from actual disassembly: field3 compared against X, field2 Y;
    # field0 converted to source read pointer, field1 dest store pointer.
    for case in CASES:
        d=FIX/case;dims=struct.unpack('<8I',(d/'shape.u32').read_bytes());w,h=dims[:2];elements=3*w*h
        row={'folder':str(d),'shape':rec(d/'shape.u32'),'input':rec(d/'input.f16'),'oracle':rec(d/'pool.ref.f16'),'width':w,'height':h,'elements':elements,'runtime_ref':{}}
        need(case==f'{w}x{h}-half' and dims[2]==0 and dims[7]==1 and row['input']['bytes']>=8*elements and row['oracle']['bytes']==2*elements,'fixture shape')
        for mode,(_,_,_,suffix) in VAR.items():
            path=WORK/(case+'-'+suffix+'.out.f16');row['runtime_ref'][mode]=rec(path,row['oracle']['sha256'])
            row['runtime_ref'][mode]['log']=rec(WORK/f'quality-{case}-{suffix}.log' if case!='16x16-half' or mode=='native' else WORK/'quality-16x16-v3.log')
        fixtures[case]=row
    return {'shaders':shader,'fixtures':fixtures,'mapping':{'0':'source address','1':'destination address','2':'height','3':'width'},
            'scope':'same original raw JITs and SYCL/CPU oracle, 64-byte nonzero device-address offsets with guards, no kernel rewrite','gpu':False}


def prepare():
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not PRE.exists() and not BIN.exists(),'CPU preflight only')
    r=source_contract();cmd=['c++','-std=c++23','-O2','-Wall','-Wextra','-Werror','-Wno-missing-field-initializers','-I.','-I/home/ta2b/ajp-deps-main/include',str(HERE/'pool_bda_vk.cpp'),'-lvulkan','-o',str(BIN)]
    with (HERE/'bda-compile.log').open('x') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=90,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    help=subprocess.check_output([str(BIN),'--help'],text=True,timeout=10);need('emulated|native' in help,'CPU help')
    r.update(binary=rec(BIN),source=rec(HERE/'pool_bda_vk.cpp'),helper=rec(ROOT/'src/gpu/slang/vulkan.h'),compile=cmd,quality_order=[[m,c] for c in CASES for m in VAR],bench_order=['emulated','native','native','emulated','native','emulated','emulated','native'])
    dump(PRE,r);print('CPU actual BDA both variants PASS',r['binary']['sha256'])


def check():
    r=read(PRE);live=source_contract()
    need(live['shaders']==r['shaders'] and live['fixtures']==r['fixtures'],'JIT/fixture changed')
    for x in ('binary','source','helper'):rec(r[x]['path'],r[x]['sha256'])
    return r


def quantile(v,p):
    v=sorted(v);x=(len(v)-1)*p;i=int(x);j=min(i+1,len(v)-1);return v[i]+(x-i)*(v[j]-v[i])


def run(phase):
    r=check();quality=HERE/'bda-quality-gpu-v1';out=quality if phase=='quality' else HERE/'bda-bench-gpu-v1';need(not out.exists(),'no reroll')
    if phase=='bench':
        q=read(quality/'summary.json');need(q['complete'] and len(q['rows'])==6 and q['preflight_sha256']==sha(PRE),'6/6 dual quality gate absent')
    arms=r['quality_order'] if phase=='quality' else [[m,CASES[-1]] for m in r['bench_order']]
    sys.path.insert(0,str(REPORT/'slang-cubecl/tfix-glue/backend-private-corrected-v1'));import qualify_reader as h
    result={'scope':r['scope'],'phase':phase,'preflight_sha256':sha(PRE),'gpu':True,'desktop_active':True,'rows':[]}
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();h.graphics_preflight(out)
        try:
            for j,(mode,case) in enumerate(arms):
                f=r['fixtures'][case];s=r['shaders'][mode];d=out/f'{j}-{mode}-{case}';d.mkdir();h.snapshot(d/'before.csv')
                argv=[str(BIN),'--authorized-owner',mode,s['jit']['path'],f['folder'],f['runtime_ref'][mode]['path'],'quality' if phase=='quality' else 'bench'];dump(d/'command.json',{'argv':argv,'shader_sha256':s['jit']['sha256']})
                env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')};env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
                log=d/'run.log'
                try:
                    with log.open('x') as stream:subprocess.run(argv,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=35)
                finally:h.snapshot(d/'after.csv')
                text=log.read_text();need(f"PASS quality {f['elements']} codes exact x2, both boundaries + source unchanged, UUID RTX" in text,'quality guard marker')
                row={'mode':mode,'case':case,'quality_pass':True,'codes':f['elements'],'log_sha256':sha(log)}
                if phase=='bench':
                    need('PASS post-service CPU/SYCL exact and guards' in text,'post guard')
                    for tag in ('SERVICE_US','GPU_US'):
                        vals=[float(s) for s in re.findall(r'^'+tag+r' ([0-9.eE+\-]+)$',text,re.M)];need(len(vals)==32 and all(math.isfinite(v) and v>0 for v in vals),'32 valid samples')
                        row[tag]={'samples':vals,'p50':quantile(vals,.5),'p95':quantile(vals,.95),'p99':quantile(vals,.99)}
                result['rows'].append(row);print(mode,case,'PASS',flush=True)
            result['complete']=True
        except Exception as e:result.update(complete=False,reason=str(e))
        if result['complete'] and phase=='bench':
            result['aggregate']={mode:{tag:{'p50':quantile(vals,.5),'p95':quantile(vals,.95),'p99':quantile(vals,.99)} for tag in ('SERVICE_US','GPU_US') for vals in [[v for row in result['rows'] if row['mode']==mode for v in row[tag]['samples']]]} for mode in VAR}
        dump(out/'summary.json',result)
        print(json.dumps({k:result.get(k) for k in ('complete','reason','aggregate')}));return 0 if result['complete'] else 3


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--local-authorized',choices=('quality','bench'));a=p.parse_args()
    if a.prepare:need(not a.local_authorized,'CPU preparation only');prepare()
    elif a.local_authorized:sys.exit(run(a.local_authorized))
    else:check();print('CPU preflight PASS')
