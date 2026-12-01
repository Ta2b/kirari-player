"""Qualification C3+gate(+cat), pas de chrono ; GPU exclusivement sur réservation explicite."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from oracle import job,root,shapes,sha,dump,fixture

uuid='GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31'
probe_sha='2d16ed8a5d502a48d8aebec9534a1c8ed9207efb9330849a153d3a50de354443'

def check(ok,why):
    if not ok:raise RuntimeError(why)
def snapshot(path):
    s=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=uuid,name,driver_version,temperature.gpu,power.draw,utilization.gpu,clocks.sm,memory.used','--format=csv'],text=True)
    check(uuid in s and '620.70.06' in s,'RTX/pilote');path.write_text(s)
def preflight():
    p=json.loads((job/'shader-plan.json').read_text())['arms'];check(len(p)==10,'inventaire shaders')
    for s in p.values():check(sha(s['shader'])==s['sha256'],'shader différent')
    check(sha(job/'probe')==probe_sha,'hôte différent')
    for kind in ('control','dyadic','actual'):
        f=job/f'odd-{kind}';m=json.loads((f/'manifest.json').read_text())
        for n,d in m['sha256'].items():check(sha(f/n)==d,'fixture modifiée')


def stats(raw,ref):
    a=np.memmap(raw,dtype='<f2',mode='r');b=np.memmap(ref,dtype='<f2',mode='r');check(a.size==b.size,'taille')
    mx=0.;ss=0.;changed=0
    for st in range(0,a.size,1<<20):
        x=np.asarray(a[st:st+(1<<20)]);y=np.asarray(b[st:st+(1<<20)]);check(np.isfinite(x).all() and np.isfinite(y).all(),'non fini')
        d=x.astype(np.float32)-y.astype(np.float32);mx=max(mx,float(np.max(np.abs(d))));ss+=float(np.sum(d.astype(np.float64)**2));changed+=int(np.sum(x.view('<u2')!=y.view('<u2')))
    return {'n':int(a.size),'max_abs':mx,'rms':float(np.sqrt(ss/a.size)),'different_codes':changed}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-authorized',action='store_true');p.add_argument('--out',type=Path)
    p.add_argument('--shape',choices=('odd','real','both'),default='odd');p.add_argument('--with-cat',action='store_true');p.add_argument('--native-like',action='store_true');a=p.parse_args()
    preflight()
    if not a.local_authorized:
        check(a.shape=='odd' and not a.with_cat and not a.native_like,'réservation requise');subprocess.run([str(job/'probe'),'--help'],check=True)
        print('CPU PASS : 10 SPIR-V, hôte et 3 fixtures odd ; aucun GPU');raise SystemExit(0)
    check(a.out and not a.out.exists() and a.out.resolve().parent==job,'sortie neuve')
    out=a.out.resolve()
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as l1,(root/'build/chantier-nvidia/rtx.lock').open('rb') as l2:
        for l in (l1,l2):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();snapshot(out/'gpu-before.csv');records=[]
        try:
            for shape in (('odd','real') if a.shape=='both' else (a.shape,)):
                w,h=shapes[shape]
                for kind in ('control','dyadic','actual'):
                    rec=out/f'{shape}-{kind}';rec.mkdir();t=Path(tempfile.mkdtemp(prefix='kirari-span-gate-cat.',dir='/dev/shm'));dump(rec/'scratch.json',{'path':str(t)})
                    folder=job/f'odd-{kind}' if shape=='odd' else t/'fixture';m=json.loads((folder/'manifest.json').read_text()) if shape=='odd' else fixture(folder,w,h,kind);dump(rec/'fixture.json',m)
                    arms=['split-gate','gate-stock']+(['split-cat','gate-cat-stock'] if a.with_cat else [])+(['gate-native-like'] if a.native_like else [])
                    done={}
                    for arm in arms:
                        rr=rec/arm;rr.mkdir();raw=t/f'{arm}.f16';ref=folder/('native-like.ref.f16' if arm=='gate-native-like' else 'cat.ref.f16' if arm in ('split-cat','gate-cat-stock') else 'gate.ref.f16')
                        argv=[str(job/'probe'),arm,str(job),str(folder),str(raw),str(w),str(h),kind];dump(rr/'command.json',argv);snapshot(rr/'gpu-before.csv')
                        env={**os.environ,'VK_ICD_FILENAMES':'/usr/share/vulkan/icd.d/nvidia_icd.json','VK_DRIVER_FILES':'/usr/share/vulkan/icd.d/nvidia_icd.json',
                             'XDG_CACHE_HOME':str(t/'cache'),'__GL_SHADER_DISK_CACHE_PATH':str(t/'nv-cache')}
                        with (rr/'run.log').open('w') as f:
                            try:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=90).returncode
                            except subprocess.TimeoutExpired:code=124;f.write('\nTIMEOUT 90s\n')
                        snapshot(rr/'gpu-after.csv');r={'shape':shape,'kind':kind,'arm':arm,'exitcode':code,'output_sha256':sha(raw) if raw.exists() else None,'oracle_sha256':sha(ref),'complete':False}
                        if code==0 and raw.exists() and raw.stat().st_size==ref.stat().st_size:
                            r['cpu_diagnostic']=stats(raw,ref);r['complete']=kind!='control' or r['output_sha256']==r['oracle_sha256']
                            witness={'gate-stock':'split-gate','gate-cat-stock':'split-cat'}.get(arm)
                            if witness:
                                r['split_sha256']=done[witness]['output_sha256'];r['split_exact']=r['output_sha256']==r['split_sha256'];r['complete']&=r['split_exact']
                                if not r['split_exact']:r['split_diagnostic']=stats(raw,t/f'{witness}.f16')
                        done[arm]=r;records.append(r);dump(rr/'result.json',r);dump(out/'summary.json',{'records':records,'complete':False});check(r['complete'],'qualité refusée, scratch conservé, pas de reroll')
                    shutil.rmtree(t)  # uniquement scratch propre à ce cas après succès, preuves SHA conservées.
            dump(out/'summary.json',{'records':records,'complete':True,'timing':False})
        finally:snapshot(out/'gpu-after.csv')
