"""Prototype privé de colle TFix : ratios host IEEE FP32, oracle original bit-exact intact."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

job=Path(__file__).resolve().parent
root=job.parents[4]
sys.path.insert(0,str(job.parent))
import fixture
from run_quality import check,dump,snapshot

hashes={'probe':'93946e4b215b6f8b0d0a8fccdc2b1d280cb66264a2640f1d3adfbdafaad4fa21',
        'tfix_pyramid.spv':'9f50ff0685eb9dafe09a0419c2c71783f4d4f0bac35e94e1fa8ba3d6d0cc252e',
        'tfix_pool.spv':'feb07341d3569b2a6d3e6d5c3465f4ed7d79433440a58dd050b5f17864eefe89',
        'tfix_seed.spv':'8a4ceaa0f2f016d68a777a3b0c6c0ee837e613feb713ba1fe77bbe2717efe284'}
oracle_sha='3ef5a26346957714a9141cff48fd927ffd0f9f38648d1650edc8edc0ee34efe3'
cases=[(w,h,half) for w,h in ((16,16),(22,18),(34,26),(960,540)) for half in (True,False)]


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def ratio(n,s):return int((np.float32(n)/np.float32((n+s-1)//s)).view(np.uint32))
def expected_ratios(w,h):return [ratio(n,s) for s in (8,4,2) for n in (w,h)]


def cpu():
    for name,h in hashes.items():check(sha(job/name)==h,'binaire/SPIR-V modifié')
    check(sha(job.parent/'fixture.py')==oracle_sha,'oracle altéré')
    for name in ('tfix_pool.spv','tfix_seed.spv'):check(sha(job.parent/name)==hashes[name],'shader inchangé différent')
    shader=subprocess.check_output(['spirv-dis',str(job/'tfix_pyramid.spv')],text=True)
    fpops=set(re.findall(r'(%\d+) = OpF(?:Add|Mul|Sub) ',shader));precise=set(re.findall(r'OpDecorate (%\d+) NoContraction',shader))
    check('OpFDiv' not in shader and len(fpops)==21 and fpops<=precise and 'OpDecorate %r Binding 3' in shader and 'OpBitcast %float' in shader,
          'contrat SPIR-V ratios/ordre non conservé')
    check(re.findall(r'OpCapability (\w+)',shader)==['Shader'],'nouvelle capacité GPU')
    subprocess.run(['spirv-val','--target-env','vulkan1.2',str(job/'tfix_pyramid.spv')],check=True)
    sweep=subprocess.check_output([str(job/'probe'),'--ratio-sweep'],text=True)
    got=[tuple(map(int,line.split())) for line in sweep.splitlines()]
    want=[(n,s,ratio(n,s)) for n in range(16,1921,2) for s in (8,4,2)]
    check(got==want,'ratio IEEE différent sur famille entière des dimensions')
    receipts=[]
    previous=job.parent/'gpu-quality-authorized-v1'
    for w,h,half in cases:
        name=f'{w}x{h}-'+('half' if half else 'full');mode='half' if half else 'full'
        args=[str(w),str(h),mode]
        old=subprocess.check_output([str(job.parent/'probe'),'--layout',*args],text=True).split()
        new=subprocess.check_output([str(job/'probe'),'--layout',*args],text=True).split()
        got=list(map(int,subprocess.check_output([str(job/'probe'),'--ratios',*args],text=True).split()))
        check(old==new and got==expected_ratios(w,h),'layout ou ratios différents')
        # Le code original produit exactement les mêmes fixtures, y compris les bits de padding.
        shape,raw,ref,_=fixture.arrays(w,h,half)
        shas={'shape.u32':hashlib.sha256(shape.tobytes()).hexdigest(),'input.f16':hashlib.sha256(raw.tobytes()).hexdigest(),
              'packed.ref.f16':hashlib.sha256(ref.tobytes()).hexdigest()}
        prior=previous/name/'fixture.json'
        if prior.exists():check(json.loads(prior.read_text())['sha256']==shas,'ancienne fixture changée')
        receipts.append({'name':name,'ratio_u32':got,'fixture_sha256':shas})
    return {'hashes':hashes,'oracle_sha256':oracle_sha,'ratio_sweep':len(want),'fp_ops_no_contraction':len(fpops),
            'gpu':False,'cases':receipts,'contract':'même oracle bit-exact, uniquement ratios host'}


def run(out,contract):
    check(out.parent==job and not out.exists(),'nouvelle sortie locale attendue')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();dump(out/'cpu-contract.json',contract);snapshot(out/'gpu-before.csv');records=[]
        try:
            for (w,h,half),proof in zip(cases,contract['cases']):
                name=proof['name'];rec=out/name;rec.mkdir();mode='half' if half else 'full'
                with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-tfix-host-ratio.') as t:
                    t=Path(t);folder=t/'fixture';raw=t/'out.f16';fixture.write(folder,w,h,half)
                    manifest=json.loads((folder/'manifest.json').read_text());check(manifest['sha256']==proof['fixture_sha256'],'fixture différente du prévol')
                    dump(rec/'fixture.json',manifest)
                    argv=[str(job/'probe'),str(job),str(folder),str(raw),str(w),str(h),mode];dump(rec/'command.json',argv)
                    env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                         'XDG_CACHE_HOME':str(t/'cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
                    snapshot(rec/'gpu-before.csv')
                    with (rec/'run.log').open('x') as f:
                        try:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60).returncode
                        except subprocess.TimeoutExpired:code=124;f.write('\nTIMEOUT 60s\n')
                    snapshot(rec/'gpu-after.csv')
                    ratios=folder/'ratios.u32';ratio_ok=ratios.exists() and ratios.stat().st_size==24 and np.fromfile(ratios,dtype='<u4').tolist()==proof['ratio_u32']
                    got=sha(raw) if raw.exists() else None
                    passed=code==0 and ratio_ok and got==manifest['sha256']['packed.ref.f16']
                    result={'case':name,'exitcode':code,'output_sha256':got,'expected_sha256':manifest['sha256']['packed.ref.f16'],
                            'host_ratio_sha256':sha(ratios) if ratios.exists() else None,'host_ratio_exact':bool(ratio_ok),'exact':bool(passed)}
                    if not passed and raw.exists() and raw.stat().st_size<=20*1024**2:
                        shutil.copyfile(raw,rec/'failure-output.f16')
                    dump(rec/'result.json',result);records.append(result);dump(out/'summary.json',{'records':records,'complete':False})
                    check(passed,f'{name} hors oracle ; arrêt sans seconde tentative')
            dump(out/'summary.json',{'records':records,'complete':True,'timing':False})
        finally:snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    receipt=cpu()
    if not a.local_authorized:print(json.dumps(receipt,indent=2));raise SystemExit(0)
    check(a.out is not None,'--out requis');run(a.out.resolve(),receipt)
