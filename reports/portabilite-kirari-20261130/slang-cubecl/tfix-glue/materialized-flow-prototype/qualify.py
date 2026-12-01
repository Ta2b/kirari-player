"""Colle TFix Vulkan : matérialisation explicite du flot FP16, mêmes fixtures bit-exactes."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from cpu_contract import cases,job,shape_args,validate_cpu
import blocks_fixture as fixture
from run_quality import check,dump,root,snapshot

hashes={'blocks_probe':'060d29a3e582da8d746c8c65926fd5b7a8d9ea9fe8d37ce8dadaa44e81250d61',
        'tfix_flow.spv':'4b836ed6c36e7c0beb81f29304e33eb1d29fa42e30ee3902a2f543e484808ebb',
        'tfix_glue.spv':'7900e6f14409d6906e7c32816e3530772b7ce5aecfdd83c2c031d3d8f4d3bd6b',
        'tfix_first.spv':'892a3e9c226f1d3f2fab9c75abcf12bac02189a04e2e5247d40e0b1afaecc635',
        'tfix_zone_seed.spv':'a3b75d1c3ce186738f216a8444a4c46e2ec70947bdd4b253ae276b536c98063d'}
oracle_sha='72bdea77736da64c0fddafb6e9221eb7019be08b1a94a858ff37bec92c534dc3'
network_sha='9ee99662cc83c351991c4c76cee32c9ace7ea7eb535c802014d2b3e0dc633897'
vulkan_sha='e401b09eef828f0d54b2457dbe3ae4704b8bb4eeea383eb56ded73f2767d0c85'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def cpu():
    for n,h in hashes.items():check(sha(job/n)==h,'artifact modifié')
    check(sha(job.parent/'blocks_fixture.py')==oracle_sha,'oracle changé')
    check(sha(root/'src/gpu/slang/network.h')==network_sha and sha(root/'src/gpu/slang/vulkan.h')==vulkan_sha,'barrière hôte différente')
    for n in ('tfix_first.spv','tfix_zone_seed.spv'):check(sha(job.parent/n)==hashes[n],'ancien shader différent')
    for n in ('tfix_flow.spv','tfix_glue.spv'):
        subprocess.run(['spirv-val','--target-env','vulkan1.2',str(job/n)],check=True)
        dis=subprocess.check_output(['spirv-dis',str(job/n)],text=True)
        check(re.findall(r'OpCapability (\w+)',dis)==['Shader'] and 'NoContraction' in dis,'capacité/précision changée')
        if n=='tfix_flow.spv':check('PackHalf2x16' in dis and 'OpStore' in dis,'flow non matérialisé')
        else:
            fn=dis.split('%flow_u1_u1_u1_u1_u1_ = OpFunction',1)[1].split('OpFunctionEnd',1)[0]
            check('OpFunctionCall %float %zone_read_u1_' in fn and 'PackHalf2x16' not in fn and 'prev_' not in fn,'flow warp recomputé')
    rows=validate_cpu();old=job.parent/'gpu-blocks-authorized-v1'
    for row in rows:
        w,h,mode,abi,stage=row['case'];name=f'{w}x{h}-{mode}-{abi}-x{stage}'
        prev=old/name/'fixture.json'
        if prev.exists():check(json.loads(prev.read_text())['sha256']==row['sha256'],'ancienne fixture altérée')
    return {'hashes':hashes,'oracle_sha':oracle_sha,'network_sha':network_sha,'vulkan_sha':vulkan_sha,
            'cases':rows,'gpu':False,'scope':'flux F16 matérialisé ; oracle bit-exact inchangé ; aucune perf'}


def run(out,contract,full_matrix):
    check(out.parent==job and not out.exists(),'sortie neuve locale attendue')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(root/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();dump(out/'contract.json',contract);snapshot(out/'gpu-before.csv');records=[]
        try:
            for (w,h,half,native,l),proof in zip(cases,contract['cases']):
                if not full_matrix and (w,h,half) not in ((22,18,True),(34,26,True)):continue
                mode='half' if half else 'full';abi='native' if native else 'planar';name=f'{w}x{h}-{mode}-{abi}-x{l}';rec=out/name;rec.mkdir()
                with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='kirari-tfix-materialized-flow.') as t:
                    t=Path(t);folder=t/'fixture';raw=t/'out.f16';fixture.save(folder,w,h,half,native,l)
                    manifest=json.loads((folder/'manifest.json').read_text());check(manifest['sha256']==proof['sha256'],'fixture différente')
                    dump(rec/'fixture.json',manifest)
                    argv=[str(job/'blocks_probe'),str(job),str(folder),str(raw),*shape_args(w,h,half,native,l)];dump(rec/'command.json',argv)
                    env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                         'XDG_CACHE_HOME':str(t/'cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
                    snapshot(rec/'gpu-before.csv')
                    with (rec/'run.log').open('x') as f:
                        try:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60).returncode
                        except subprocess.TimeoutExpired:code=124;f.write('\nTIMEOUT 60s\n')
                    snapshot(rec/'gpu-after.csv');got=sha(raw) if raw.exists() else None
                    log=(rec/'run.log').read_text();launches_ok=f'launches\t{2 if l==0 else 3}\n' in log
                    passed=code==0 and launches_ok and got==manifest['sha256']['zone.ref.f16']
                    if not passed and raw.exists() and raw.stat().st_size<=20*1024**2:shutil.copyfile(raw,rec/'failure-output.f16')
                    result={'case':name,'exitcode':code,'output_sha256':got,'expected_sha256':manifest['sha256']['zone.ref.f16'],
                            'launches_expected':2 if l==0 else 3,'launches_ok':launches_ok,'exact':bool(passed)}
                    dump(rec/'result.json',result);records.append(result);dump(out/'summary.json',{'records':records,'complete':False})
                    check(passed,f'{name} hors oracle ; arrêt sans seconde tentative')
            dump(out/'summary.json',{'records':records,'complete':True,'timing':False})
        finally:snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--full-matrix',action='store_true');a=p.parse_args()
    contract=cpu()
    if not a.local_authorized:print(json.dumps(contract,indent=2));raise SystemExit(0)
    check(a.out is not None,'--out requis');run(a.out.resolve(),contract,a.full_matrix)
