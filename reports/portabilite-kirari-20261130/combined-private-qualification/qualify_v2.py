#!/usr/bin/env python3
"""Distinct strict stage: repair test helper ABI, never reuse v1 plans/outputs."""
import argparse
import functools
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('combined_stage_v1',HERE/'qualify.py')
z=importlib.util.module_from_spec(spec);spec.loader.exec_module(z)
V1 = z.DEST
V2 = z.UP/'portable-combined-qualification-v2'
R2 = HERE/'strict-v2'


def activate():
    z.HERE=R2; z.DEST=V2; z.MODELS=V2/'models'; z.FIXTURES=V2/'fixtures'; z.BIN=V2/'wide-stage-probe'; z.PRE=R2/'preflight-v1.json'
    z.compile_probe=functools.partial(z.compile_probe,strict_abi=True)
    return z


def provenance():
    # Inspect the unsuccessful first stage without accepting or deleting any plans.
    from mixed_reader_cache_audit import fnv
    old=z.read(HERE/'preflight-v1.json'); fail=z.read(HERE/'425-1080-stress1080.json')
    z.need(fail['status']=='stopped' and 'SIGTERM' in fail['reason'], 'v1 not aborted as recorded')
    c=old['contracts']['425-1080']; h,w=c['height'],c['width']; r=c['reduce']; expected={}
    for i,p in enumerate(c['pieces']):
        shape=(1,3,h,w) if i==0 else (1,15 if i==1 else 28,h//r[i-1],w//r[i-1]);dims='['+','.join(map(str,shape))+']'
        model=Path(p['run_name']).stem;half='false' if i<3 else 'true'
        raw='|'.join((model,p['run_sha256'],dims,half,'10de:2782:NVIDIA:620.70.06:9b118180','12','10'))
        expected[model+'-'+fnv(raw)+'.ajpvk']=model+'-'+fnv(raw+'|strict')+'.ajpvk'
    got=z.inventory(V1/'425-1080/cache/vulkan'); plans={k:v for k,v in got.items() if k.endswith('.ajpvk')}
    z.need(plans and set(plans)<=set(expected),'v1 unexpected keys, not exclusively non-strict')
    return {'scope':'v1 stopped before numerical result; incorrect harness passed non-strict BackendOptions',
            'v1_failure_sha256':z.sha(HERE/'425-1080-stress1080.json'),'actual_v1_non_strict':plans,
            'non_strict_to_expected_strict_keys':expected,
            'code':'RC11 BackendOptions gained tfix_private before strict_precision; stock test backend_rig.cpp took BackendOptions by value; recompiled private4 rig and caller, removed unrelated stale test TUs; no change to combined backend, graph, guard or GPU computation.'}


def cpu_layout_receipt(proof):
    d=V2/'compile';source=d/'options_layout.cpp'
    source.write_text('''#include "gpu/vulkan/backend/vulkan_backend.h"
#include <cstdio>
int main() {
  kirari::gpu::vk::BackendOptions o{.strict_precision=true,.rife_fused_for_tests=true};
  auto b=reinterpret_cast<const char*>(&o);
  auto off=[&](const bool& v){return reinterpret_cast<const char*>(&v)-b;};
  std::printf("size=%zu strict=%td rife=%td values=%d,%d\\n",sizeof(o),off(o.strict_precision),off(o.rife_fused_for_tests),o.strict_precision,o.rife_fused_for_tests);
}
''')
    pre=z.read(z.PRE); old=z.read(HERE/'preflight-v1.json'); cmd=list(pre['probe']['commands']['backend_rig.cpp'])
    args=[cmd[0]]; i=1
    while i<len(cmd):
        a=cmd[i];i+=1
        if a in ('-c','-o'):i+=1;continue
        args.append(a)
    inc=lambda a:a.startswith('-I'+str(z.TF)) or a.startswith('-I'+str(z.OLD/'engine-private'))
    for flavor in ('stock','private4'):
        argv=args if flavor=='private4' else [a for a in args if not inc(a)]
        dst=d/('options-'+flavor);command=[*argv,str(source),'-o',str(dst)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TMPDIR=str(d))
        with (R2/('layout-'+flavor+'.log')).open('x') as out:
            subprocess.run(command,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=60,cwd=z.BUILD,env=env)
        value=subprocess.check_output([str(dst)],text=True,timeout=10).strip()
        proof[flavor]={'layout':value,'binary_sha256':z.sha(dst),'command':command}
    z.need(proof['stock']['layout']!=proof['private4']['layout'] and 'values=1,1' in proof['private4']['layout'],'ABI layout/new fields proof')
    proof['combined_backend_sha256']=pre['module_sha256'];proof['v2_probe_sha256']=pre['probe']['sha256'];proof['v1_probe_sha256']=old['probe']['sha256'];proof['gpu']=False
    # Catch listing is CPU-only; proves only intended hidden wide cases are present.
    listing=subprocess.check_output([str(z.BIN),'--list-tests','[.rife_wide_425_stress],[.rife_wide_425_nia],[.rife_wide_lite_stress],[.rife_wide_lite_nia]'],text=True,timeout=10)
    (R2/'test-list.log').write_text(listing)
    z.dump(R2/'strict-abi-repair.json',proof)
    print('strict ABI proof:',proof['stock']['layout'],proof['private4']['layout'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--case',choices=z.CASES);p.add_argument('--fixture',choices=z.SCENES);p.add_argument('--local-authorized',action='store_true');a=p.parse_args()
    if a.prepare:
        z.need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not a.local_authorized and not R2.exists(),'CPU v2 preparation')
        proof=provenance();R2.mkdir();activate();z.prepare();cpu_layout_receipt(proof)
    else:
        activate();proof=z.read(R2/'strict-abi-repair.json');z.need(proof['v2_probe_sha256']==z.sha(z.BIN) and a.case and a.fixture,'v2 guard')
        if a.local_authorized:sys.exit(z.capture(a.case,a.fixture))
        else:z.check_stage(a.case,a.fixture);print('CPU strict v2 preflight PASS',a.case,a.fixture)


if __name__=='__main__':main()
